"""Config-only routing regressions. No network, no checkpoint loader."""

import json, sys, gzip, gc
from pathlib import Path
from unittest.mock import patch
import verify_overlay_cpu as ref
from nnde.forward import forward
from nnde import validate, build


def specs():
    for group in ("overlay12", "holdout12"):
        with gzip.open(Path(__file__).parent / "baselines" / (group + ".json.gz")) as f:
            for key, s in json.load(f).items():
                if not s["complete"]:
                    yield key, s


def check(out, mode, existing=False):
    rows = []
    for key, spec in specs():
        dest = out / mode
        dest.mkdir(exist_ok=True, parents=True)
        file = dest / (key + ".json")
        with patch(
            "socket.socket.connect", side_effect=AssertionError("offline")
        ), patch(
            "transformers.PreTrainedModel.from_pretrained",
            side_effect=AssertionError("checkpoint"),
        ):
            d = (
                json.loads(file.read_text())
                if existing
                else forward(spec["config"], "anonymous/case", scenario=mode)
            )
            validate(d)
            f = d["forward"]
            assert f["complete"] and d["results"] and f["assumptions"]
            assert all(
                t["device"] == "meta"
                for m in d["modules"]
                for t in m["tensors"]
                if not t["buffer"]
            )
            reg = [[m["path"], m["type"], m["parent"]] for m in d["modules"]]
            assert reg == spec["registered"] and f["inputs"] == spec["inputs"]
            assert all(
                d["events"][r["event"]]["op"] == "topk"
                and d["events"][r["event"]]["assumption"] == i
                for i, r in enumerate(f["assumptions"])
            )
            ref.cases = {key: dict(spec, policy=mode, cpuPrefix=f["rows"], edges=[])}
            obs = ref.audit(key, 421)
            assert obs["rows"] == len(f["rows"]) and not obs["mismatch"]
            outputs = [
                d["events"][int(v.split(":")[0])]["outputs"][int(v.split(":")[1])][
                    "shape"
                ]
                for v in d["results"]
            ]
            assert obs["output"] == outputs
            assert obs["routes"] == [r["counts"] for r in f["assumptions"]]
            rows.append(
                dict(
                    repo=spec["repo"],
                    scenario=mode,
                    registered=len(reg),
                    returned=obs["rows"],
                    events=len(d["events"]),
                    routes=len(obs["routes"]),
                    empty=len(obs["empty"]),
                    matched=True,
                )
            )
            if not existing:
                d["name"] = spec["repo"]
                f["revision"] = spec["revision"]
                file.write_text(json.dumps(d, separators=(",", ":")))
            (out / (mode + ".json")).write_text(json.dumps(rows, indent=2))
            del d, f, obs
            ref.cases = {}
            gc.collect()
    assert len(rows) == 5
    if mode == "spread" and not existing:
        key = max(
            zip([k for k, _ in specs()], rows), key=lambda pair: pair[1]["events"]
        )[0]
        spec = dict(specs())[key]
        first = json.loads((out / "spread" / (key + ".json")).read_text())
        strict = forward(spec["config"], spec["repo"])
        assert not strict["results"] and not strict["forward"]["complete"]
        build(
            first,
            out / "routes.html",
            examples=[out / "compact" / (key + ".json"), strict],
        )


if __name__ == "__main__":
    for mode in ("compact", "spread"):
        check(Path(sys.argv[1]), mode, "--existing" in sys.argv)
