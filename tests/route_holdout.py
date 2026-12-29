"""Supplemental frozen-engine challenge. Report failures without replacing any case."""

import gc, json, sys, traceback
from pathlib import Path
from unittest.mock import patch
import verify_overlay_cpu as ref
from nnde.forward import forward
from nnde import validate


def check(specs, root):
    root.mkdir(exist_ok=True, parents=True)
    report = []
    for i, s in enumerate(specs):
        previous = None
        for policy in ("strict", "spread", "compact"):
            result = dict(repo=s["repo"], revision=s["revision"], mode=policy)
            report.append(result)
            try:
                with patch(
                    "socket.socket.connect", side_effect=AssertionError("offline")
                ), patch(
                    "transformers.PreTrainedModel.from_pretrained",
                    side_effect=AssertionError("checkpoint"),
                ):
                    d = forward(
                        s["config"],
                        "anonymous",
                        scenario=policy,
                        tokens=s.get("tokens", 16),
                    )
                    validate(d)
                    f = d["forward"]
                    reg = [[m["path"], m["type"], m["parent"]] for m in d["modules"]]
                    filters = [
                        [e["control"]["total"], e["control"]["selected"]]
                        for e in d["events"]
                        if e.get("control", {}).get("kind") == "capacity"
                    ]
                    result.update(
                        filters=filters,
                        controls=sum("control" in e for e in d["events"]),
                        model=f["model"],
                        modules=len(reg),
                        calls=len(f["rows"]),
                        events=len(d["events"]),
                        inputs=f["inputs"],
                        complete=f["complete"],
                        stop=d.get("blocked") or d.get("failure"),
                        choices=len(f.get("assumptions", [])),
                        seconds=f["seconds"],
                    )
                    assert all(
                        t["device"] == "meta"
                        for m in d["modules"]
                        for t in m["tensors"]
                        if not t["buffer"]
                    )
                    d["name"] = s["repo"]
                    f["revision"] = s["revision"]
                    (root / f"{i}-{policy}.json").write_text(
                        json.dumps(d, separators=(",", ":"))
                    )
                    if previous is None:
                        previous = reg[: d["registeredCount"]]
                    assert previous == reg[: d["registeredCount"]]
                    result["sameTree"] = True
                    if f["complete"] and (policy == "strict" or result["choices"]):
                        ref.cases = {
                            "anonymous": dict(
                                s,
                                model=f["model"],
                                policy=None if policy == "strict" else policy,
                                parameters=f["parameters"],
                                registered=reg,
                                inputs=f["inputs"],
                                cpuPrefix=f["rows"],
                                edges=[],
                                missed=[],
                            )
                        }
                        obs = ref.audit("anonymous", 421)
                        assert obs["rows"] == len(f["rows"]) and not obs["mismatch"]
                        assert obs["routes"] == [
                            r["counts"]
                            for r in f.get("assumptions", [])
                            if r["kind"] in ("topk", "max.dim", "argmax")
                        ]
                        if filters:
                            assert obs["filters"] == filters, (obs["filters"], filters)
                        assert obs["output"] == [
                            d["events"][int(v.split(":")[0])]["outputs"][
                                int(v.split(":")[1])
                            ]["shape"]
                            for v in d["results"]
                        ]
                        result.update(cpuMatched=True, outputs=obs["output"])
                    del d, f
            except Exception as e:
                result["error"] = type(e).__name__ + " " + str(e)[:300]
                traceback.print_exc()
            finally:
                ref.cases = {}
                gc.collect()
                print(result, flush=True)
                (root / "results.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    check(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))
