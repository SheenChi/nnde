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
    args = parser.parse_args()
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


if __name__ == "__main__":
    main()
