"""Check frozen CPU denominators and per-edge misses, allowing new recoveries."""

import json, hashlib
import sys
from pathlib import Path


def comparison(src):
    cpu = json.loads((src / "results.json").read_text())
    meta = json.loads((src / "forward.json").read_text())
    if len(cpu["cases"]) != 8 or len(meta) != 4:
        raise ValueError("incomplete run")
    keys = (
        "referencePairs",
        "model",
        "repo",
        "revision",
        "inputs",
        "registered",
        "ops",
        "reads",
        "cutOps",
        "inactive",
        "prefix",
        "siblings",
        "missed",
    )
    rows = []
    for r in cpu["cases"] + meta:
        if (
            not r.get("complete", True)
            or r.get("unconfirmed")
            or r.get("unsupported")
            or r.get("unseen")
            or r.get("indirect")
            or len(r["missed"]) != r["siblings"] - r["matched"]
        ):
            raise ValueError(
                f"incomplete trace or unverified edges in {r.get('model',r.get('repo'))}"
            )
        if "repo" in r:
            r["referencePairs"] = hashlib.sha256(
                json.dumps(r["directPairs"]).encode()
            ).hexdigest()
        rows.append({k: r[k] for k in keys if k in r})
    return [cpu["seed"], cpu["torch"], cpu["vision"], rows]


def verify(src):
    expected = json.loads(
        (Path(__file__).parent / "baselines" / "neutral.json").read_text()
    )
    actual = comparison(src)
    if actual[:3] != expected[:3]:
        raise ValueError("Use the frozen seed and torch/vision versions")
    for a, b in zip(actual[3], expected[3], strict=True):
        new = set(map(tuple, a.pop("missed"))) - set(map(tuple, b.pop("missed")))
        if new or a != b:
            raise ValueError(f"changed reference or new missed pairs {new}: {a} vs {b}")
    print("12 reference cases checked, no newly missing pairs")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
