"""Rebuild the 12 offline records and 40 injected faults from pinned test data."""

import gzip
import json
from pathlib import Path
import sys
from test_holdout import records
from nnde import build


def main(output):
    with gzip.open(Path(__file__).parent / "baselines" / "holdout12.json.gz") as f:
        cases = json.load(f)
    variants = {k: [] for k in ("auto", "50", "10", "85", "op")}
    for case in cases.values():
        for key, d in records(case):
            d["forward"]["revision"] = case["revision"]
            name = case["repo"]
            if key != "auto":
                suffix = "算子故障注入 50%" if key == "op" else "受控中断 " + key + "%"
                name = name.split("/")[-1] + " · " + suffix
                d["forward"]["notes"].append("合成测试 · " + suffix)
            d["name"] = name
            variants[key].append(d)
    docs = [d for group in variants.values() for d in group]
    assert len(docs) == 52
    build(docs[0], output, examples=docs[1:])


if __name__ == "__main__":
    main(sys.argv[1])
