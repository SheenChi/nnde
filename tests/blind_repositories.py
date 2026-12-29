"""Post-freeze HF sampling and measurement. Commit cohort before executing any model."""

import argparse, concurrent.futures, json, re, time, urllib.parse, urllib.request
from pathlib import Path
from deploy.release import fingerprint, known
from nnde import build, validate
from nnde.repository import catalog, discover
from nnde.probe import verify
from nnde.source_flow import graph
from nnde.comparison import rates

TOPICS = (
    "cifar10",
    "mnist",
    "autoencoder",
    "speech-enhancement",
    "speaker",
    "denoise",
    "unet",
    "cnn",
    "super-resolution",
    "resnet",
    "vocoder",
    "audio",
    "image-classification",
    "ecg",
    "lstm",
    "segmentation",
    "pytorch",
    "deblur",
    "mlp",
    "keyword-spotting",
)


def search(topic):
    url = "https://huggingface.co/api/models?" + urllib.parse.urlencode(
        dict(search=topic, sort="downloads", direction=-1, limit=250, full="true")
    )
    for attempt in range(3):
        try:
            raw = json.load(urllib.request.urlopen(url, timeout=20))
            break
        except OSError:
            if attempt == 2:
                return []
    rows = []
    for r in raw:
        if (
            r.get("gated")
            or r.get("private")
            or r.get("library_name") not in (None, "pytorch", "torch")
            or "transformers" in r.get("tags", [])
        ):
            continue
        files = [e["rfilename"] for e in r.get("siblings", [])]
        py = [
            n for n in files if re.search(r"(model|net|layer|arch|cnn).*\.py$", n, re.I)
        ]
        ck = [
            n
            for n in files
            if n.endswith((".safetensors", ".ckpt", ".bin", ".pt", ".pth"))
            and not re.search("optim|training_args|scheduler", n)
        ]
        if not py or not ck or not r.get("sha"):
            continue
        file = min(ck, key=lambda k: (not k.endswith(".safetensors"), len(k), k))
        rows.append(
            dict(
                repo=r["id"],
                revision=r["sha"],
                topic=topic,
                file=file,
                library=r.get("library_name"),
            )
        )
    return rows


def select(exclude):
    seen = known() | set(exclude)
    chosen = []
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for rows in pool.map(search, TOPICS):
            for r in rows:
                if r["repo"].lower() in seen:
                    continue
                chosen.append(r)
                seen.add(r["repo"].lower())
                break
            if len(chosen) >= 14:
                break
    return chosen


def fetch(row):
    for retry in range(3):
        try:
            data = catalog(
                "https://huggingface.co/" + row["repo"],
                row["file"],
                row["revision"],
                include_paths=True,
            )
            if "files" in data:
                raise ValueError("checkpoint selection")
            cfg = {}
            docs, declared, clues = discover(data, data.pop("paths"), metadata=cfg)
            return [data, docs, sorted(declared), sorted(clues), cfg]
        except (ValueError, OSError) as exc:
            if retry == 2:
                return dict(status="metadata", reason=str(exc)[:160])
            time.sleep(1)


def main(args):
    q = args.run / "unseen"
    q.mkdir(exist_ok=True)

    def frozen():
        if (
            json.loads((args.run / "freeze.json").read_text())["snapshot"]
            != fingerprint()
        ):
            raise RuntimeError("Engine changed")

    frozen()
    cohort = q / "cohort.json"
    if args.action == "select":
        if cohort.exists():
            raise RuntimeError("cohort already selected")
        exclude = json.loads(args.exclude.read_text()) if args.exclude else []
        rows = select(exclude)
        with cohort.open("x") as f:
            json.dump(rows, f, indent=2)
        print(cohort.read_text(), flush=True)
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            for i, raw in enumerate(pool.map(fetch, rows)):
                (q / f"raw{i}.json").write_text(json.dumps(raw))
        return
    rows = json.loads(cohort.read_text())
    results = []
    graphs = []
    for i, r in enumerate(rows):
        raw = json.loads((q / f"raw{i}.json").read_text())
        doc = None
        try:
            if isinstance(raw, dict):
                probe = raw
            else:
                d, s, decl, cl, cfg = raw
                if (
                    d["repo"].lower() != r["repo"].lower()
                    or d["revision"] != r["revision"]
                    or d["file"] != r["file"]
                ):
                    raise ValueError("identity mismatch")
                r["transformersImport"] = any(
                    re.search(
                        r"^\s*(?:import\s+transformers|from\s+transformers(?:\.|\s))",
                        t,
                        re.M,
                    )
                    for name, t in s.values()
                )
                r["torchImport"] = any(
                    re.search(
                        r"^\s*(?:import\s+torch\b|from\s+torch(?:\.|\s))", t, re.M
                    )
                    for name, t in s.values()
                )
                doc = graph(d, s, decl, cl)
                validate(doc)
                verify(doc, d, s, cfg)
                probe = doc["hf"]["probe"]
                r.update(
                    entry=doc["hf"]["analysis"]["entry"],
                    weights=doc["hf"]["weights"],
                    staticReads=doc["hf"]["analysis"]["reads"],
                    source=doc["hf"]["source"],
                )
                graphs.append(doc)
                if probe["status"] == "ok":
                    r.update(
                        {
                            k: doc["hf"]["comparison"][k]
                            for k in ("staticOnly", "forwardOnly")
                        }
                    )
        except Exception as e:
            probe = dict(status="analysis-failed", reason=type(e).__name__)
        results.append(dict(**r, probe=probe))
        print(i, r["repo"], probe["status"], probe.get("functions", {}), flush=True)
    ok = [r["probe"] for r in results if r["probe"]["status"] == "ok"]
    totals = {
        m: rates(*(sum(pr[m][k] for pr in ok) for k in ("tp", "fp", "fn")))
        for m in ("modules", "functions")
    }
    report = dict(
        freeze=fingerprint(),
        total=len(results),
        success=len(ok),
        entered=sum(bool(r.get("entry")) for r in results),
        matched=sum(bool(r["probe"].get("matched")) for r in results),
        pooled=totals,
        rows=results,
    )
    frozen()
    (q / "report.json").write_text(json.dumps(report, indent=2))
    (q / "records.json").write_text(json.dumps(graphs))
    if graphs:
        build(graphs[0], q / "blind-cpu.html", examples=graphs[1:])
    print(totals)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("action", choices=["select", "verify"])
    a.add_argument("run", type=Path)
    a.add_argument("--exclude", type=Path)
    main(a.parse_args())
