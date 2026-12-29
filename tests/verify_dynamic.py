"""Frozen seven-repository regression and capacity overflow stress case."""

import gzip, json, sys
from pathlib import Path
from nnde import build
import blind_forward, route_holdout


def verify(out):
    out.mkdir(exist_ok=True, parents=True)
    with gzip.open(Path(__file__).parent / "baselines/dynamic7.json.gz") as f:
        specs = json.load(f)
    strict = specs["challenge"]
    stress = specs["stress"]
    assert len({s["repo"] for s in strict + stress}) == 7
    blind_forward.check(out, strict)
    rows = json.loads((out / "forward.json").read_text())
    assert len(rows) == 3 and [r["siblings"] for r in rows] == [295, 243, 317]
    assert all(
        r["matched"] == r["siblings"]
        and r["complete"]
        and not (r["unsupported"] or r["indirect"] or r["unseen"])
        for r in rows
    )
    # Measure filtering on the unmodified capacity from the public config.
    extra = [
        dict(s, tokens=80) for s in stress if s["config"].get("expert_capacity") == 64
    ]
    assert len(extra) == 1
    route_holdout.check(stress + extra, out)
    check = json.loads((out / "results.json").read_text())
    assert len(check) == 15
    for row in check:
        assert row.get("sameTree") and "error" not in row, row
        if row["mode"] == "strict":
            assert (
                not row["choices"]
                and not row["complete"]
                and row["stop"]["reason"] == "value"
            )
        else:
            assert row["complete"] and row["cpuMatched"] and row["choices"]
    assert (
        check[-2]["filters"] == [[80, 80]] * 12
        and check[-1]["filters"] == [[80, 64]] * 12
    )
    assert check[3]["controls"] >= 1
    docs = [
        out / (str(i) + "-" + mode + ".json")
        for i in (4, 1, 0, 2)
        for mode in ("compact", "spread", "strict")
    ]
    build(json.loads(docs[0].read_text()), out / "controls.html", examples=docs[1:])
    print(
        "7 retained public configs, 4 paired routing scenarios and 1 capacity stress pair OK"
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
