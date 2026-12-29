"""Offline tests of complete versus value-dependent execution, with unmodified configs."""

import gzip
import json
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

BASE = Path(__file__).parent / "baselines"


@unittest.skipUnless(importlib.util.find_spec("transformers"), "install .[forward]")
class BranchTests(unittest.TestCase):
    def trace(self, key):
        from nnde.forward import forward
        from nnde import validate

        with gzip.open(BASE / (key + ".json.gz")) as stream:
            baseline = json.load(stream)
        with patch(
            "transformers.PreTrainedModel.from_pretrained", side_effect=AssertionError
        ), patch("socket.socket.connect", side_effect=AssertionError):
            d = forward(
                baseline["config"],
                "unseen/network",
                preprocessor=baseline.get("preprocessor"),
            )
        validate(d)
        self.assertTrue(
            all(
                t["device"] == "meta"
                for m in d["modules"]
                for t in m["tensors"]
                if not t["buffer"]
            )
        )
        return d, baseline

    def test_real_input_contracts(self):
        for key in ("sig", "swin", "vilt", "llava"):
            with self.subTest(key=key):
                d, baseline = self.trace(key)
                self.assertTrue(d["forward"]["complete"])
                self.assertNotIn("blocked", d)
                self.assertTrue(d["results"])
                if "cpu" in baseline:
                    # Wrapper classes may be renamed between library releases.
                    # Preserve exact path, order and all I/O ports across versions.
                    def signature(rows):
                        return [(r["path"], r["inputs"], r["outputs"]) for r in rows]

                    rows = d["forward"]["rows"]
                    self.assertEqual(signature(rows), signature(baseline["cpu"]))
                    if d["forward"]["transformers"] == "4.57.6":
                        self.assertEqual(rows, baseline["cpu"])
                if key == "llava":
                    self.assertEqual(d["forward"]["inputs"]["input_ids"], [1, 592])
                    self.assertEqual(
                        d["forward"]["rows"][-1]["outputs"][0], [1, 592, 32064]
                    )
                    (scatter,) = [e for e in d["events"] if e["op"] == "masked_scatter"]
                    self.assertEqual(len(scatter["inputs"]), 3)
                    sources = [
                        d["events"][int(k.split(":")[0])]["outputs"][0]
                        for k in scatter["inputs"]
                    ]
                    self.assertEqual(
                        [v["shape"] for v in sources],
                        [[1, 592, 4096], [1, 592, 4096], [576, 4096]],
                    )
                # Dispatch decomposition is version dependent. These independent
                # reference reads are pinned to the tested main environment.
                if (
                    d["forward"]["torch"].startswith("2.8.0")
                    and d["forward"]["transformers"] == "4.57.6"
                ):
                    self.check_reads(d, baseline)

    def check_reads(self, d, baseline):
        ids = {}
        ops = []
        for i, e in enumerate(d["events"]):
            if e["kind"] == "input":
                ids[i] = "input:" + e["op"]
            elif e["kind"] == "op":
                ids[i] = str(len(ops))
                ops.append(e)
        self.assertEqual(len(ops), len(baseline["direct"]))
        extras = []
        for j, (e, (name, reads, shapes)) in enumerate(zip(ops, baseline["direct"])):
            actual = set()
            for key in e["inputs"]:
                event, slot = key.split(":")
                source = ids[int(event)]
                actual.add(
                    source if source.startswith("input:") else source + ":" + slot
                )
            self.assertEqual(e["op"], name)
            self.assertEqual([v["shape"] for v in e["outputs"]], shapes)
            self.assertTrue(set(reads) <= actual, (j, reads, actual))
            if actual - set(reads):
                extras.append([j, sorted(actual - set(reads))])
        self.assertEqual(extras, baseline["extra"])

    def test_no_fabricated_routes(self):
        for key in ("switch", "mix", "super", "zoe"):
            with self.subTest(key=key):
                d, _ = self.trace(key)
                self.assertFalse(d["forward"]["complete"])
                self.assertEqual(d["results"], [])
                self.assertEqual(d["blocked"]["event"], len(d["events"]) - 1)
                last = d["events"][-1]
                self.assertIn(last["op"], ("nonzero", "_local_scalar_dense"))
                self.assertEqual(d["blocked"]["op"], last["op"])
                self.assertTrue(last["inputs"])
                self.assertFalse(last["outputs"])
                self.assertFalse(
                    any(".experts." in r["path"] for r in d["forward"]["rows"])
                )

    def test_optional_processor_is_pinned_and_only_used_for_missing_size(self):
        from nnde.forward import MissingImageSize
        from nnde.service import run

        source = "unseen/network"
        config = ({}, source, "abc123")
        processor = ({"size": 224}, source, "abc123")
        with patch.dict("os.environ"), patch(
            "nnde.service.config", side_effect=[config, processor]
        ) as read, patch(
            "nnde.forward.forward", side_effect=[MissingImageSize(), {"forward": {}}]
        ) as trace:
            result = run(source)
            read.assert_called_with(
                source + "/tree/abc123", False, "preprocessor_config.json"
            )
            self.assertEqual(trace.call_args.kwargs["preprocessor"], processor[0])
            self.assertEqual(result["forward"]["revision"], "abc123")
        with patch.dict("os.environ"), patch(
            "nnde.service.config", return_value=config
        ) as read, patch("nnde.forward.forward", side_effect=ValueError("bad config")):
            with self.assertRaisesRegex(ValueError, "bad config"):
                run(source)
            read.assert_called_once_with(source, False)

    def test_unrelated_failure_still_raises(self):
        import torch
        from nnde.trace import capture

        class Bad(torch.nn.Module):
            def forward(self, x):
                raise RuntimeError("unrelated")

        with self.assertRaisesRegex(RuntimeError, "unrelated"):
            capture(Bad(), args=(torch.zeros(1),), allow_partial=True)
