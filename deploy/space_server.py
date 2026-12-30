"""Public, read-only NNDE metadata service. No local trace or inference routes."""
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import closing
from http import HTTPStatus
from pathlib import Path

HUB = "https://huggingface.co/"
PART = r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}"
ROUTE = re.compile(rf"/api/model/({PART}/{PART})/({PART})")
SHA = re.compile("[0-9a-f]{40}")
MIB = 1024 ** 2
LIMIT = 12 * MIB
SLOTS = threading.BoundedSemaphore(5)


class Problem(Exception):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


class HubRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        u = urllib.parse.urlsplit(newurl)
        host = u.hostname or ""
        if (u.scheme != "https" or u.username is not None or u.port not in (None, 443)
                or not (host == "huggingface.co" or host.endswith((".hf.co", ".huggingface.co")))):
            raise Problem(502, "Unexpected Hub storage redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def metadata(repo, branch):
    if not ROUTE.fullmatch(f"/api/model/{repo}/{branch}") or ".." in repo + branch:
        raise Problem(400, "Invalid repository or revision")
    audit = []
    deadline = time.monotonic() + 38
    client = urllib.request.build_opener(HubRedirect)

    def read(path, limit, start=None):
        url = HUB + path
        headers = {"User-Agent": "NNDE/0.1 public-metadata", "Accept-Encoding": "identity"}
        span = None
        if start is not None:
            span = f"{start}-{start + limit - 1}"
            headers["Range"] = "bytes=" + span
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise Problem(504, "Hub request timed out")
        request = urllib.request.Request(url, headers=headers)
        with closing(client.open(request, timeout=min(12, remaining))) as response:
            if span and (response.status != 206 or not re.fullmatch(
                rf"bytes {span}/[0-9]+", response.headers.get("Content-Range", "")
            )):
                raise Problem(502, "Storage did not return the requested header range")
            if not span and response.status != 200:
                raise Problem(502, "Unexpected Hub response")
            if int(response.headers.get("Content-Length", 0)) > limit:
                raise Problem(413, "Metadata exceeds the size limit")
            buf = response.read(limit + 1)
            if len(buf) > limit or (span and len(buf) != limit):
                raise Problem(502, "Metadata length mismatch")
        audit.append(dict(url=url, range=span, bytes=len(buf)))
        return buf

    def read_json(path, limit):
        result = json.loads(read(path, limit))
        if not isinstance(result, dict):
            raise Problem(422, "Expected a JSON object")
        return result

    info = read_json("api/models/" + repo + "/revision/" + branch, 4 * MIB)
    revision = info.get("sha", "")
    if not SHA.fullmatch(revision) or (SHA.fullmatch(branch) and revision != branch):
        raise Problem(502, "Hub revision mismatch")
    files = {item["rfilename"] for item in info["siblings"]}
    prefix = repo + "/raw/" + revision + "/"
    if "config.json" not in files:
        raise Problem(422, "No root config.json in this repository")
    config = read_json(prefix + "config.json", MIB)
    index = next((key for key in ("model.safetensors.index.json",
                                  "pytorch_model.bin.index.json") if key in files), None)
    if index:
        weights = read_json(prefix + index, LIMIT).get("weight_map")
        label = index
    else:
        candidates = sorted(f for f in files if re.fullmatch(r"[\w.-]+\.safetensors", f)
                            and ".." not in f and "-of-" not in f)
        name = "model.safetensors" if "model.safetensors" in candidates else (
            candidates[0] if len(candidates) == 1 else None
        )
        if not name:
            raise Problem(422, "Expected a shard index or a single Safetensors checkpoint")
        path = f"{repo}/resolve/{revision}/{name}"
        size = int.from_bytes(read(path, 8, 0), "little")
        if size < 2 or size > LIMIT:
            raise Problem(413, "Invalid or oversized Safetensors header")
        weights = read_json_header(read(path, size, 8))
        label = name + " · Header only"
    if not isinstance(weights, dict) or not 0 < len(weights) <= 60000:
        raise Problem(422, "Expected 1 to 60,000 tensor names")
    result = dict(id=repo, revision=revision, file=label, weights=weights,
                  config=config, audit=audit)
    # Source is optional, bounded text. Never import or execute repository files.
    kind = config.get("model_type")
    if isinstance(kind, str) and re.fullmatch(r"[\w-]+", kind):
        target = "modeling_" + kind.replace("-", "_") + ".py"
        sources = sorted(f for f in files if re.fullmatch(r"modeling_\w+\.py", f))
        local = target if target in sources else sources[0] if len(sources) == 1 else None
        try:
            if local:
                text = read(prefix + local, 2 * MIB).decode()
                if "def forward(" in text:
                    result["src"] = dict(url=HUB + prefix + local, body=text)
            elif "README.md" in files:
                result["card"] = read(prefix + "README.md", MIB).decode()
        except (Problem, OSError, UnicodeError):
            pass
    return result


def read_json_header(buf):
    weights = json.loads(buf)
    if not isinstance(weights, dict):
        raise Problem(422, "Invalid Safetensors header")
    weights.pop("__metadata__", None)
    return {key: {"dtype": value["dtype"], "shape": value["shape"]}
            for key, value in weights.items()}


def application(env, start_response):
    method = env["REQUEST_METHOD"]
    path = env["PATH_INFO"]

    def respond(code, data):
        html = isinstance(data, bytes)
        body = data if html else json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
        start_response(f"{code} {HTTPStatus(code).phrase}", [
            ("Content-Type", ("text/html" if html else "application/json") + "; charset=utf-8"),
            ("X-Content-Type-Options", "nosniff"), ("Cache-Control", "no-store"),
            ("Content-Length", str(len(body))),
        ])
        return [] if method == "HEAD" else [body]

    if method not in ("GET", "HEAD"):
        return respond(405, {"error": "Read only"})
    if path in ("/", "/index.html"):
        return respond(200, Path(__file__).with_name("index.html").read_bytes())
    if path == "/health":
        return respond(200, {"status": "ok"})
    match = ROUTE.fullmatch(path)
    if not match or env.get("QUERY_STRING") or ".." in path or method != "GET":
        return respond(404, {"error": "Unknown model endpoint"})
    if not SLOTS.acquire(blocking=False):
        return respond(429, {"error": "Space busy. Retry shortly."})
    try:
        return respond(200, metadata(*match.groups()))
    except Problem as exc:
        return respond(exc.code, {"error": str(exc)})
    except urllib.error.HTTPError as exc:
        exc.close()
        code = exc.code if exc.code in (401, 403, 404, 429) else 502
        return respond(code, {"error": f"Hub HTTP {exc.code}. Check public access and revision."})
    except TimeoutError:
        return respond(504, {"error": "Hub request timed out"})
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        return respond(502, {"error": "Unable to retrieve valid Hub metadata"})
    finally:
        SLOTS.release()


if __name__ == "__main__":
    from waitress import serve
    serve(application, host="0.0.0.0", port=7860, threads=8,
          max_request_body_size=1024, connection_limit=80)
