"""Loopback-only service. Each forward runs in a fresh, offline HF worker."""

import json
from contextlib import redirect_stdout
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

from . import build

PART = r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*"


def repository(value):
    m = re.fullmatch(
        rf"(?:https://huggingface\.co/)?({PART}/{PART})(?:/(?:tree|blob|resolve)/({PART})(?:/config\.json)?)?/?",
        value.strip(),
    )
    if not m or ".." in value:
        raise ValueError("请使用 https://huggingface.co/组织/模型 或 组织/模型")
    return m[1], m[2] or "main"


class HubOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith("https://huggingface.co/"):
            raise ValueError("只允许 Hugging Face 配置")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def config(source, local, filename="config.json"):
    path = Path(source)
    limit = 2 * 1024 * 1024
    if local and path.is_file():
        path = path.with_name(filename) if filename != "config.json" else path
        with path.open("rb") as f:
            data = f.read(limit + 1)
        title = path.parent.name or path.stem
        revision = "local"
    else:
        title, revision = repository(source)
        url = f"https://huggingface.co/{title}/resolve/{revision}/{filename}"
        with urllib.request.build_opener(HubOnly).open(url, timeout=20) as response:
            revision = response.headers.get("x-repo-commit", revision)
            data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("配置超过 2 MiB")
    return json.loads(data), title, revision


def run(source, libraries=(), local=False, **options):
    raw, title, revision = config(source, local)
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1"
    )
    from .forward import MissingImageSize, forward

    try:
        d = forward(raw, title, libraries, **options)
    except MissingImageSize:
        # Consult a sibling metadata file only when the selected class
        # actually needs an image and neither config supplies dimensions.
        ref = source if revision == "local" else f"{title}/tree/{revision}"
        try:
            prep, _, _ = config(ref, local, "preprocessor_config.json")
        except (OSError, ValueError):
            prep = {}
        d = forward(raw, title, libraries, preprocessor=prep, **options)
    d["forward"]["revision"] = revision
    try:
        import resource

        scale = 1024**2 if sys.platform == "darwin" else 1024
        d["forward"]["peakMiB"] = round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale
        )
    except ImportError:
        pass
    return d


def worker():
    try:
        payload = json.load(sys.stdin)
        with redirect_stdout(sys.stderr):
            data = run(**payload)
        json.dump(data, sys.stdout, allow_nan=False, separators=(",", ":"))
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(1)


def serve(
    port,
    libraries,
    examples,
    fallback_python=None,
    fallback_libraries=(),
    extra_python=(),
):
    with tempfile.TemporaryDirectory() as folder:
        path = build(None, Path(folder) / "index.html", examples=examples)
        page = (
            path.read_text(encoding="utf-8")
            .replace("connect-src blob:", "connect-src 'self' blob:")
            .replace("<body>", '<body data-local-forward="1">')
            .encode()
        )
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, body, mime="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def fail(self, code, error):
            self.send(code, json.dumps({"error": str(error)}).encode())

        def do_GET(self):
            if self.headers.get("Host") != host or self.path != "/":
                self.fail(404, "Not found")
            else:
                self.send(200, page, "text/html")

        def do_POST(self):
            if (
                self.path not in ("/forward", "/catalog", "/verify")
                or self.headers.get("Host") != host
                or self.headers.get("Origin") != "http://" + host
                or self.headers.get_content_type() != "application/json"
            ):
                return self.fail(403, "仅允许本机页面请求")
            if not lock.acquire(blocking=False):
                return self.fail(409, "另一条追踪任务正在运行")
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size < 4096:
                    raise ValueError("无效请求长度")
                self.connection.settimeout(10)
                args = json.loads(self.rfile.read(size))
                if self.path in ("/catalog", "/verify"):
                    if (
                        not isinstance(args, dict)
                        or set(args) - {"source", "revision", "file"}
                        or not args.get("source")
                        or not all(isinstance(v, str) for v in args.values())
                    ):
                        return self.fail(400, "无效目录请求")
                    from .repository import analyze

                    try:
                        result = analyze(
                            **args,
                            check=self.path == "/verify",
                            interpreters=[fallback_python],
                        )
                    except (ValueError, OSError) as error:
                        return self.fail(422, str(error)[:180])
                    except Exception:
                        return self.fail(422, "元数据格式不受支持")
                    return self.send(
                        200, json.dumps(result, separators=(",", ":")).encode()
                    )
                if (
                    not isinstance(args, dict)
                    or set(args)
                    - {"source", "tokens", "valid", "frames", "scenario", "decisions"}
                    or not isinstance(args.get("source"), str)
                ):
                    raise ValueError("无效参数")
                repository(args["source"])
                for k, v in args.items():
                    if k == "scenario" and v not in ("strict", "spread", "compact"):
                        raise ValueError("无效情景")
                    if k == "decisions" and (
                        not isinstance(v, str) or not re.fullmatch(r"[01]{0,64}", v)
                    ):
                        raise ValueError("布尔选择只支持 0 和 1")
                    if k not in ("source", "scenario", "decisions") and type(v) != int:
                        raise ValueError("长度必须是整数")
                start = time.perf_counter()
                proc = subprocess.run(
                    [sys.executable, "-m", "nnde.service"],
                    input=json.dumps(dict(args, libraries=libraries)).encode(),
                    capture_output=True,
                    timeout=100,
                )
                # Only a local launch option may select another interpreter.
                # Do not retry model errors or import code named by an HTTP request.
                others = (
                    [(fallback_python, fallback_libraries)] if fallback_python else []
                )
                others.extend((path, ()) for path in extra_python)
                for interpreter, providers in others:
                    if not proc.returncode or "本机未注册" not in proc.stderr.decode(
                        errors="replace"
                    ):
                        break
                    proc = subprocess.run(
                        [str(interpreter), "-m", "nnde.service"],
                        input=json.dumps(dict(args, libraries=providers)).encode(),
                        capture_output=True,
                        timeout=max(1, 100 - (time.perf_counter() - start)),
                    )
                if proc.returncode:
                    message = proc.stderr.decode(errors="replace").strip().splitlines()
                    raise ValueError(message[-1][:480] if message else "追踪进程退出")
                trace = json.loads(proc.stdout)
                trace["forward"]["requestSeconds"] = round(
                    time.perf_counter() - start, 2
                )
                self.send(
                    200,
                    json.dumps(
                        trace, ensure_ascii=False, separators=(",", ":")
                    ).encode(),
                )
            except subprocess.TimeoutExpired:
                self.fail(408, "追踪超时，已结束工作进程")
            except (ValueError, TypeError, TimeoutError) as e:
                self.fail(422, e)
            finally:
                lock.release()

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as httpd:
        host = f"127.0.0.1:{httpd.server_port}"
        print("NNDE listening on http://" + host + "/", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    worker()
