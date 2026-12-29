"""URL to static graph against pinned, independent CPU references.

--cpu explicitly replays the reviewed fixtures (requires PyTorch).
No model code runs in the default gate or the URL parser.
"""

import argparse, concurrent.futures, gzip, hashlib, json, os, subprocess, time
from pathlib import Path
from nnde import build
from nnde.comparison import compare, rates
from nnde.repository import discover, catalog
from nnde.source_flow import graph

BASE = Path(__file__).parent / "baselines"
CASES = json.loads((BASE / "paired.json").read_text())
REF = BASE / "forward_edges.json.gz"


def fetch(i, cache):
    row = CASES[i]
    if cache:
        result = json.loads((cache / f"{i}.json").read_text())
    else:
        for attempt in range(3):
            try:
                data = catalog(
                    "https://huggingface.co/" + row["repo"],
                    row["file"],
                    row["rev"],
                    include_paths=True,
                )
                docs, decl, clues = discover(data, data.pop("paths"))
                result = data, docs, decl, clues
                check_data(row, data, docs)
                break
            except (AssertionError, OSError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(1)
    check_data(row, *result[:2])
    return result


def check_data(row, data, docs):
    assert (
        data["revision"] == row["rev"] and data["repo"].lower() == row["repo"].lower()
    )
    assert len(data["weights"]) == row["weights"] and data["file"] == row["file"]
    files = {name: body for name, body in docs.values()}
    for spec in row.get("sources", []):
        assert (
            hashlib.sha256(files.get(spec["file"], "").encode()).hexdigest()
            == spec["sha256"]
        ), spec


def measure(doc, ref, annotate=False):
    return {
        k: compare(doc, ref[k], k == "functions", annotate and k == "functions")
        for k in ("modules", "functions")
    }


def pooled(rows, key):
    return {
        mode: rates(
            *(
                sum(r[key][mode][k] for r in rows if key in r)
                for k in ("tp", "fp", "fn")
            )
        )
        for mode in ("modules", "functions")
    }


def replay(records):
    from forward_edges import run, torch

    torch.set_num_threads(2)
    refs = {}
    for i, (row, data) in enumerate(zip(CASES, records)):
        if not row["entry"]:
            continue
        refs[str(i)] = []
        for inputs in [row["inputs"], *row.get("variants", [])]:
            case = dict(row, inputs=inputs)
            result = run(case, *data[:2], 37)
            assert result == run(case, *data[:2], 101)
            refs[str(i)].append(result)
        print("CPU", row["entry"], len(refs[str(i)]), flush=True)
    return json.loads(json.dumps(refs))


def main(args):
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        records = list(pool.map(lambda i: fetch(i, args.cache), range(len(CASES))))
    if args.cpu:
        refs = replay(records)
        (folder / REF.name).write_bytes(
            gzip.compress(json.dumps(refs, separators=(",", ":")).encode(), mtime=0)
        )
        if args.record:
            return
        assert refs == json.loads(gzip.decompress(REF.read_bytes()))
    else:
        refs = json.loads(gzip.decompress(REF.read_bytes()))
    docs = []
    rows = []
    for i, (r, data) in enumerate(zip(CASES, records)):
        doc = graph(*data)
        docs.append(doc)
        h = doc["hf"]
        entry = h["analysis"]["entry"]
        row = dict(repo=r["repo"], revision=r["rev"], entry=entry)
        rows.append(row)
        if r["entry"] is None:
            assert (
                not entry
                and h["inventory"]
                and not h["analysis"]["reads"]
                and h["analysis"]["declarations"]
            )
            continue
        assert entry and entry.endswith("." + r["entry"] + ".forward"), entry
        ref, *variants = refs[str(i)]
        row["current"] = measure(doc, ref, True)
        row["inputs"] = r["inputs"]
        h["comparison"].update(
            inputs=r["inputs"], seeds=[37, 101], randomWeights=True, device="cpu"
        )
        if args.previous:
            row["previous"] = measure(
                json.loads((args.previous / f"{i}.json").read_text()), ref
            )
        stat = row["current"]["functions"]
        print(r["repo"], stat["tp"], stat["fp"], stat["fn"], flush=True)
        if variants:
            assert len(variants) == len(r["variants"])
            union = {
                k: dict(
                    edges=set(tuple(e) for v in [ref, *variants] for e in v[k]["edges"])
                )
                for k in ref
            }
            row["union"] = measure(doc, union)
            row["variants"] = [
                dict(inputs=inputs, **measure(doc, v))
                for inputs, v in zip(r["variants"], variants)
            ]
            h["comparison"]["otherRuns"] = len(variants)
            h["comparison"]["observedElsewhere"] = [
                pair
                for pair in stat["staticOnly"]
                if pair in union["functions"]["edges"]
            ]
            assert not any(x["functions"]["fn"] for x in row["variants"])
            assert not row["union"]["functions"]["fp"]
    totals = pooled(rows, "current")
    report = dict(models=rows, current=totals)
    if args.previous:
        report["previous"] = pooled(rows, "previous")
    (folder / "report.json").write_text(json.dumps(report, indent=2))
    (folder / "records.json").write_text(json.dumps(docs, ensure_ascii=False))
    print(totals, flush=True)
    assert len(rows) == 8 and len(refs) == 7
    assert (
        totals["modules"]["fn"]
        == totals["modules"]["fp"]
        == totals["functions"]["fn"]
        == 0
    )
    assert totals["functions"]["fp"] <= 7 and totals["functions"]["tp"] >= 3524
    page = build(docs[0], folder / "models.html", examples=docs[1:])
    subprocess.run(
        ["node", "tests/blind-browser.cjs", page],
        env=dict(os.environ, NNDE_SOURCE_TEST="1"),
        check=True,
    )
    subprocess.run(["node", "tests/paired-browser.cjs", page], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--previous", type=Path)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--record", action="store_true")
    main(p.parse_args())
