"""Automatic instantiation gate. CPU setup receives only ordinary repository metadata."""

import json, sys, gzip
from pathlib import Path
from nnde import build
from nnde.catalog import catalog
from nnde.repository import discover
from nnde.source_flow import graph
from nnde.probe import verify
from nnde.comparison import compare
from verify_paired import CASES, REF, check_data


def check(folder):
    folder.mkdir(exist_ok=True, parents=True)
    refs = json.loads(gzip.decompress(REF.read_bytes()))
    docs = []
    for i, row in enumerate(CASES):
        data = catalog(row["repo"], row["file"], row["rev"], include_paths=True)
        cfg = {}
        source, declared, clues = discover(data, data.pop("paths"), metadata=cfg)
        check_data(row, data, source)
        doc = graph(data, source, declared, clues)
        # Never pass test expected entry, kwargs, reference shapes or edge set.
        verify(doc, data, source, cfg)
        h = doc["hf"]
        pr = h["probe"]
        print(i, row["repo"], pr, flush=True)
        if str(i) not in refs:
            assert pr["status"] == "no-entry" and "comparison" not in h
        else:
            assert pr["status"] == "ok" and pr["matched"] == row["weights"]
            for mode in ("modules", "functions"):
                old = compare(doc, refs[str(i)][0][mode], mode == "functions")
                assert all(pr[mode][k] == old[k] for k in ("tp", "fp", "fn"))
                if mode == "functions":
                    for k in ("staticOnly", "forwardOnly"):
                        assert h["comparison"][k] == old[k]
        docs.append(doc)
    (folder / "records.json").write_text(json.dumps(docs))
    build(docs[0], folder / "auto.html", examples=docs[1:])


if __name__ == "__main__":
    check(Path(sys.argv[1]))
