"""Build a standalone Static Space. Run from the project root with python -m deploy.build_space TARGET."""
import argparse
import base64
import gzip
import json
import re
import shutil
from pathlib import Path

from nnde import build, validate


def pack_record(path):
    """Only pass manually reviewed public, synthetic, shape-only traces."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    validate(doc)
    info = doc.get("forward", {})
    repo = doc.get("name", "")
    revision = info.get("revision", "")
    if (
        doc.get("sourceKind") != "meta" or doc.get("sample") != 0
        or doc.get("lines") or doc.get("failure") or not doc.get("results")
        or info.get("complete") is not True or info.get("assumptions")
        or info.get("scope") or not re.fullmatch(r"[a-f0-9]{40}", revision)
        or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo)
        or any(
            set(out) - {"shape", "dtype", "device"}
            for event in doc["events"] for out in event["outputs"]
        )
    ):
        raise ValueError("Expected a pinned, complete, shape-only Forward recording")
    data = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = base64.b64encode(gzip.compress(data.encode(), mtime=0)).decode("ascii")
    return dict(id=repo, revision=revision, payload=payload)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="New or empty directory")
    parser.add_argument(
        "--public-trace", type=Path, action="append", default=[],
        help="Embed a reviewed public shape-only Forward JSON. Inspect for sensitive data first.",
    )
    parser.add_argument("--docker", action="store_true",
                        help="Build a Docker Space with live, same-origin Hub metadata access")
    args = parser.parse_args()
    if args.docker and args.public_trace:
        parser.error("Docker imports use live metadata. Omit --public-trace.")
    entries = [pack_record(path) for path in args.public_trace]
    if len({e["id"] for e in entries}) != len(entries):
        parser.error("Choose one revision per repository.")
    target = args.target.resolve()
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        parser.error("Choose an empty target directory.")
    here = Path(__file__).resolve().parent
    # Keep the default build free of external records. Never scan user folders.
    page = build(None, target / "index.html")
    if entries:
        data = json.dumps(entries, separators=(",", ":"))
        tag = '<script type="application/json" id="hubSnapshots">' + data + "</script>"
        text = page.read_text(encoding="utf-8")
        page.write_text(text.replace("<body>", "<body>" + tag, 1), encoding="utf-8")
    for source in (here / "README.md", here.parent / "LICENSE", here.parent / "THIRD_PARTY.txt"):
        shutil.copyfile(source, target / source.name)

    if not args.docker:
        text = page.read_text(encoding="utf-8").replace(
            "<body>", '<body data-hub-mirror="1">', 1
        ).replace("connect-src blob:", "connect-src blob: https://hf-mirror.com", 1)
        page.write_text(text, encoding="utf-8")
        readme = target / "README.md"
        readme.write_text(readme.read_text(encoding="utf-8") +
            "\nIf direct access is blocked, choose **Load via hf-mirror.com** to send the "
            "public model ID and revision to a third-party mirror for this import only. "
            "The mirror may lag behind Hugging Face. Check the revision in the graph.\n",
            encoding="utf-8")
    if args.docker:
        html = page.read_text(encoding="utf-8").replace(
            "<body>", '<body data-hub-service="1">', 1
        ).replace("connect-src blob: https://huggingface.co https://*.hf.co",
                  "connect-src 'self' blob:", 1)
        if "data-hub-service" not in html or "connect-src 'self'" not in html:
            raise ValueError("Unexpected viewer template")
        page.write_text(html, encoding="utf-8")
        readme = target / "README.md"
        text = readme.read_text(encoding="utf-8").replace(
            "sdk: static\napp_file: index.html", "sdk: docker\napp_port: 7860"
        ).replace("Public repository imports request metadata from Hugging Face and",
                  "The Space server reads live public Hub metadata by repository ID and revision. "
                  "It only reads configuration, indexes, headers and optional source text. "
                  "The browser never needs to connect directly to the Hub. It")
        readme.write_text(text, encoding="utf-8")
        shutil.copyfile(here / "space_server.py", target / "space_server.py")
        (target / "Dockerfile").write_text(
            "FROM python:3.12-slim\n"
            "RUN pip install --no-cache-dir waitress==3.0.2\n"
            "WORKDIR /app\n"
            "COPY index.html space_server.py ./\n"
            "USER 1000:1000\n"
            "EXPOSE 7860\n"
            'CMD ["python", "-B", "space_server.py"]\n',
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
