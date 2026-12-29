"""Offline comparison of anonymous Forward records against native CPU execution."""

import json, sys, gzip
from pathlib import Path
from unittest.mock import patch
import verify_overlay_cpu as reference
from nnde.forward import forward
from nnde import build, validate


def check(output, specs=None):
    if specs is None:
        with gzip.open(Path(__file__).parent / "baselines" / "anonymous.json.gz") as f:
            specs = json.load(f)
    report = []
    docs = []
    output.mkdir(exist_ok=True, parents=True)
    for i, s in enumerate(specs):
        key = f"Anonymous-{i+1}"
        with patch(
            "socket.socket.connect", side_effect=AssertionError("offline")
        ), patch(
            "transformers.PreTrainedModel.from_pretrained",
            side_effect=AssertionError("checkpoint"),
        ):
            d = forward(s["config"], key)
            validate(d)
            f = d["forward"]
            assert all(
                t["device"] == "meta"
                for m in d["modules"]
                for t in m["tensors"]
                if not t["buffer"]
            )
            f["revision"] = s["revision"]
            reg = [[m["path"], m["type"], m["parent"]] for m in d["modules"]]
            inactive = set(map(tuple, d["structureFlow"].get("inactive", [])))
            edges = [e for e in d["structureFlow"]["edges"] if tuple(e) not in inactive]
            sf = d["structureFlow"]
            scoped = []
            for field in ("callEdges", "routes"):
                for path in sf.get(field, []):
                    a, b = path["sites"][0][0], path["sites"][-1][0]
                    if a != b and reg[a][2] == reg[b][2]:
                        scoped.append([a, b, path["lines"][-1]])
            reference.cases = {
                key: dict(
                    s,
                    registered=reg,
                    model=f["model"],
                    parameters=f["parameters"],
                    cpuPrefix=f["rows"],
                    inputs=f["inputs"],
                    edges=edges + scoped,
                    missed=[],
                )
            }
            obs = reference.audit(key, 421)
            count = obs["modules"]
            assert count == d["registeredCount"] and len(reg) >= count
            extra = d["modules"][count:]
            assert all(m.get("runtimeOnly") and m["parent"] == -1 for m in extra)
            assert [m["type"] for m in extra] == obs["runtimeOnly"]
            if f["complete"]:
                assert obs["rows"] == len(f["rows"])
            local = {tuple(e[:2]) for e in sf.get("localOnly", [])}
            # Audit every declared relation too. A local definition with
            # no source-level entry should never hide a CPU-observed edge.
            assert all(t == "unseen" for a, b, t in obs["edges"] if (a, b) in local)
            direct = set(map(tuple, obs["direct"]))
            hints = {(a, b) for a, b, _ in edges}
            additions = {(a, b) for a, b, _ in scoped} - hints
            hints.update(additions)
            report.append(
                dict(
                    repo=s["repo"],
                    revision=s["revision"],
                    inputs=f["inputs"],
                    complete=f["complete"],
                    registered=count,
                    runtimeOnly=obs["runtimeOnly"],
                    prefix=len(f["rows"]),
                    stop=d.get("blocked", {}).get("op"),
                    siblings=len(direct),
                    scopePairs=sorted(additions),
                    directPairs=sorted(direct),
                    matched=len(hints & direct),
                    missed=sorted(direct - hints),
                    unsupported=[e for e in obs["edges"] if e[2] == "unsupported"],
                    static=len(hints),
                    indirect=sum(t == "indirect" for a, b, t in obs["edges"]),
                    localOnly=sorted(local),
                    unseen=sum(
                        t == "unseen" and (a, b) not in local
                        for a, b, t in obs["edges"]
                    ),
                )
            )
            (output / "forward.json").write_text(json.dumps(report, indent=2))
            d["name"] = s["repo"]
            docs.append(d)
    build(docs[0], output / "forward.html", examples=docs[1:])


if __name__ == "__main__":
    check(
        Path(sys.argv[1]),
        json.loads(Path(sys.argv[2]).read_text()) if len(sys.argv) > 2 else None,
    )
