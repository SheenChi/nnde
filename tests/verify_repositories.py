"""Pinned public checkpoint and repository regressions, no ML dependencies."""

import json, sys, os, subprocess, concurrent.futures, time
from pathlib import Path
from nnde import build, validate
from nnde.repository import analyze

CASES = json.loads((Path(__file__).parent / "baselines/repositories.json").read_text())


def check(idx, d):
    validate(d)
    row = CASES[idx]
    h = d["hf"]
    a = h["analysis"]
    e = d["events"]
    calls = d["calls"]
    assert h["revision"] == row["rev"] and h["file"] == row["file"]
    assert (
        h["weights"] == row["weights"] == sum(len(m["tensors"]) for m in d["modules"])
    )
    assert a["entry"] and a["entry"].endswith("." + row["entry"] + ".forward"), a[
        "entry"
    ]
    assert not h["inventory"] and d["results"] and a["reads"] > 0
    assert all(not x.get("gap") or not x["inputs"] for x in e)
    paths = [calls[x["call"]]["attr"] for x in e]

    def through(*stages):
        reached = set()
        for stage in stages:

            def hit(i):
                return (
                    paths[i] == stage
                    or paths[i].startswith(stage + ".")
                    or e[i]["op"] == stage
                )

            if not reached:
                reached = {i for i in range(len(e)) if hit(i)}
            else:
                seen = reached.copy()
                for i, x in enumerate(e):
                    if any(int(k.split(":")[0]) in seen for k in x["inputs"]):
                        seen.add(i)
                reached = {i for i in seen if hit(i)}
            assert reached, (idx, stage)

    if idx == 0:
        through("h", "MatMult", "IndexWrite", "MatMult", "Add")
        assert {"encoder.weight", "decoder.weight"} <= {
            x.get("parameterKey") for x in e
        }
    elif idx == 1:
        through(
            "x",
            *[f"encoder.{i}" for i in range(0, 12, 2)],
            *[f"decoder.{i}" for i in range(0, 10, 2)],
        )
        assert a["uncalled"] == 0
    elif idx == 2:
        assert a["declared"]
        through("waveform", "conv_block1", "conv_block4", "rnn", "fc_audioset")
    elif idx == 3:
        through("conv_first", "layers.0", "layers.5", "conv_after_body", "upsample")
        assert any(x.get("alternatives") for x in e)
    elif idx == 4:
        through(
            "in_conv",
            "restoration_blocks.0",
            "restoration_blocks.4",
            "sr_blocks.0",
            "sr_blocks.7",
            "sr_conv",
        )
        assert {"self.upsample_1", "self.hr_head"} <= set(a["unbound"])
        assert "final_conv" not in paths
    elif idx == 5:
        through("x", "dnn")
        assert "ambiguous binding · dnn" in a["opaque"]
    elif idx == 6:
        for dest in ("mask_decoder", "phase_decoder"):
            through("dense_encoder", *[f"TSTransformer.{i}" for i in range(4)], dest)
            assert not any(
                paths[int(k.split(":")[0])].startswith("dense_encoder.")
                for i, x in enumerate(e)
                if paths[i].startswith(dest + ".")
                for k in x["inputs"]
            )
        assert any(x["path"] == "TSTransformer" and x["count"] == 4 for x in a["loops"])
    elif idx == 7:
        assert a["declared"] and a["entry"] == "birefnet.BiRefNet.forward"
        assert not any(
            m["type"] == "PyramidVisionTransformerImpr" for m in d["modules"]
        )
        through("x", "bb", "decoder")
    print(row["repo"], a["entry"], a["reads"], len(a["gaps"]), flush=True)


def fetch(idx):
    case = CASES[idx]
    for attempt in range(3):
        try:
            d = analyze(
                "https://huggingface.co/" + case["repo"], case["file"], case["rev"]
            )
            check(idx, d)
            return d
        except (OSError, AssertionError):
            if attempt == 2:
                raise
            time.sleep(1)


def main(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        docs = list(pool.map(fetch, range(len(CASES))))
    (folder / "records.json").write_text(json.dumps(docs, ensure_ascii=False))
    page = build(docs[0], folder / "models.html", examples=docs[1:])
    subprocess.run(
        ["node", "tests/blind-browser.cjs", page],
        check=True,
        env=dict(os.environ, NNDE_SOURCE_TEST="1"),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
