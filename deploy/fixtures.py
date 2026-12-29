"""Restore test-only JSON metadata after reviewing docs/fixture-sources.md."""

import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
FILES = {"config": "config.json", "preprocessor": "preprocessor_config.json"}


def read_config(ref, revision, key, cache):
    repo = ref["source"]
    if not re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", repo) or not re.fullmatch(
        r"[a-f0-9]{40}", revision
    ):
        raise ValueError("Expected a pinned Hub repository")
    name = FILES[key]
    if cache is None:
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
        with urlopen(url, timeout=45) as response:
            raw = response.read(8 * 1024 * 1024)
    else:
        raw = (cache / (revision + (".pre" if key == "preprocessor" else ""))).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
        raise ValueError(f"Unexpected content for {repo}@{revision}/{name}")
    result = json.loads(raw)
    if ref.get("compact_labels"):
        result["num_labels"] = len(result.pop("id2label"))
        result.pop("label2id")
    return result


def restore(value, cache):
    if isinstance(value, list):
        for child in value:
            restore(child, cache)
    elif isinstance(value, dict):
        if "config" in value and "revision" in value:
            for key in FILES.keys() & value.keys():
                value[key] = read_config(value[key], value["revision"], key, cache)
        else:
            for child in value.values():
                restore(child, cache)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Offline directory with files named by full revision, with .pre for processor JSON")
    args = parser.parse_args()
    for spec in sorted((ROOT / "tests/specs").glob("*.json.gz")):
        replay = spec.name == "regression-replay.json.gz"
        dest = ROOT / ("docs" if replay else "tests/baselines") / (spec.stem if replay else spec.name)
        obj = json.loads(gzip.decompress(spec.read_bytes()))
        restore(obj, args.cache)
        if dest.exists():
            existing = dest.read_bytes()
            if json.loads(existing if replay else gzip.decompress(existing)) != obj:
                raise ValueError(f"Refusing to replace modified {dest.name}")
            continue
        raw = json.dumps(obj, separators=(",", ":")).encode()
        with dest.open("xb") as stream:
            stream.write(raw if replay else gzip.compress(raw, mtime=0))
        print("Restored", dest.name)


if __name__ == "__main__":
    main()
