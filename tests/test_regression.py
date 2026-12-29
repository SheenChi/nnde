"""Compare every registered call against separate CPU hook recordings."""

import gzip
import importlib.util
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

HERE = Path(__file__).parent / "baselines"


@unittest.skipUnless(importlib.util.find_spec("transformers"), "install .[forward]")
class ForwardRegression(unittest.TestCase):
    def check(self, case, index=0, library=None, **kwargs):
        from nnde.forward import forward
        from nnde import validate

        with gzip.open(HERE / (case + ".json.gz")) as stream:
            baseline = json.load(stream)
        with patch(
            "transformers.PreTrainedModel.from_pretrained", side_effect=AssertionError
        ), patch("socket.socket.connect", side_effect=AssertionError):
            d = forward(
                baseline["config"], "unseen", [library] if library else [], **kwargs
            )
        validate(d)
        expected = baseline["cpu"][index]
        actual = d["forward"]["rows"]
        self.assertEqual(len(actual), len(expected))
        for i, (a, b) in enumerate(zip(actual, expected)):
            self.assertEqual(
                a, b, f"{case} call {i} at {b['path']} differs from CPU: {a} vs {b}"
            )
        return d

    def test_bart(self):
        d = self.check("bart")
        self.assertEqual(len(d["forward"]["rows"][-1]["outputs"]), 2)

    def test_mobile(self):
        d = self.check("mobile")
        self.assertEqual(
            [
                int(d["calls"][e["call"]]["attr"].split(".")[-1])
                for e in d["events"]
                if e["op"] == "add.Tensor"
            ],
            [1, 3, 4, 6, 7, 8, 10, 11, 13, 14],
        )

    def test_waveform(self):
        d = self.check("wav")
        self.assertEqual(d["forward"]["rows"][-1]["outputs"], [[1, 49, 32]])

    @unittest.skipUnless(
        os.getenv("NNDE_TEST_LIBRARY"),
        "requires reviewed local MOSS provider in a compatible environment",
    )
    def test_multimodal(self):
        for index, valid in enumerate([100, 200]):
            with self.subTest(valid=valid):
                d = self.check(
                    "moss",
                    index,
                    os.environ["NNDE_TEST_LIBRARY"],
                    valid=valid,
                    tokens=2,
                )
                inputs = d["forward"]["inputs"]
                self.assertEqual(inputs["input_ids"], [1, [15, 27][index]])
                self.assertEqual(
                    d["events"][list(inputs).index("audio_feature_lengths")][
                        "controlRead"
                    ],
                    "tolist",
                )
                self.assertEqual(
                    d["events"][list(inputs).index("audio_chunk_mapping")][
                        "controlRead"
                    ],
                    "item",
                )
                (join,) = [e for e in d["events"] if e["op"] == "masked_scatter"]
                parents = [d["events"][int(k.split(":")[0])] for k in join["inputs"]]
                self.assertEqual(
                    [e["outputs"][0]["shape"] for e in parents],
                    [[1, inputs["input_ids"][1], 1024]] * 2
                    + [[inputs["input_ids"][1] - 2, 1024]],
                )
                self.assertEqual(
                    [e["op"].split(".")[0] for e in parents],
                    ["embedding", "expand", "cat"],
                )
