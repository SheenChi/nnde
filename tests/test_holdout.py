"""Offline registered-structure and fault-injection tests. No model repository imports."""

from contextlib import ExitStack
from unittest.mock import patch
from pathlib import Path
import gzip
import json
import unittest
import importlib.util


def controlled_forward(model, kw, index, bad_shape=False):
    from nnde.forward import record
    from nnde.trace import leaves

    n = 0

    def interrupt(module, args, output):
        nonlocal n
        n += 1
        if n == index:
            if bad_shape:
                value = leaves(output)[0]
                value.view(value.numel() + 1)
            raise RuntimeError("controlled interruption")

    with ExitStack() as stack:
        for module in model.modules():
            stack.enter_context(module.register_forward_hook(interrupt))
        return record(model, kw, allow_partial=True)


def records(spec):
    import nnde.forward as nf
    from nnde import validate

    def trace():
        d = nf.forward(spec["config"], "unseen/network")
        validate(d)
        return d

    full = trace()
    yield "auto", full
    if not spec["complete"]:
        return
    for percent, op in [(10, False), (50, False), (85, False), (50, True)]:
        index = max(1, len(spec["cpuPrefix"]) * percent // 100)
        original = nf.record

        def inject(model, kw, **options):
            # Restore the stock capture function before installing test hooks.
            with patch.object(nf, "record", original):
                return controlled_forward(model, kw, index, op)

        with patch.object(nf, "record", inject):
            fault = trace()
        yield ("op" if op else str(percent)), fault


@unittest.skipUnless(
    importlib.util.find_spec("transformers") and importlib.util.find_spec("torch"),
    "install .[forward]",
)
class HoldoutRegression(unittest.TestCase):
    def test_unseen_and_interrupted(self):
        import torch, transformers

        if (torch.__version__.split("+")[0], transformers.__version__) != (
            "2.8.0",
            "4.57.6",
        ):
            self.skipTest("Exact CPU baselines use torch 2.8.0 and transformers 4.57.6")
        with gzip.open(Path(__file__).parent / "baselines" / "holdout12.json.gz") as f:
            cases = json.load(f)
        self.assertEqual(len(cases), 12)
        totals = [0, 0, 0]
        for spec in cases.values():
            with self.subTest(repo=spec["repo"]), patch(
                "socket.socket.connect", side_effect=AssertionError
            ), patch(
                "transformers.PreTrainedModel.from_pretrained",
                side_effect=AssertionError,
            ):
                for key, d in records(spec):
                    f = d["forward"]
                    self.assertTrue(
                        all(
                            t["device"] == "meta"
                            for m in d["modules"]
                            for t in m["tensors"]
                            if not t["buffer"]
                        )
                    )
                    reg = [
                        [m[k] for k in ("path", "type", "parent")] for m in d["modules"]
                    ]
                    self.assertEqual(len(reg), len(spec["registered"]))
                    self.assertTrue(reg == spec["registered"])
                    self.assertEqual(f["inputs"], spec["inputs"])
                    self.assertEqual(f["complete"], key == "auto" and spec["complete"])
                    self.assertEqual(bool(d["results"]), f["complete"])
                    if key == "auto":
                        full = d
                        totals[0] += 1
                        self.assertTrue(f["rows"] == spec["cpuPrefix"])
                        self.assertEqual(d.get("blocked", {}).get("op"), spec["stop"])
                        edges = {
                            (a, b)
                            for a, b, line in d["structureFlow"]["edges"]
                            if line > 0
                        }
                        self.assertEqual(edges, {(a, b) for a, b, t in spec["edges"]})
                        self.assertFalse(set(map(tuple, spec["serial"])) - edges)
                        self.assertFalse(set(map(tuple, spec["missed"])) & edges)
                    else:
                        self.assertEqual(d["structureFlow"], full["structureFlow"])
                        bad = key == "op"
                        totals[1 + int(bad)] += 1
                        num = max(
                            1, len(spec["cpuPrefix"]) * (50 if bad else int(key)) // 100
                        )
                        self.assertTrue(f["rows"] == spec["cpuPrefix"][: num - 1])
                        if bad:
                            self.assertEqual(d["blocked"]["reason"], "operator")
                            self.assertEqual(
                                d["blocked"]["event"], len(d["events"]) - 1
                            )
                            self.assertFalse(d["events"][-1]["outputs"])
                        else:
                            self.assertIn("controlled interruption", d["failure"])
                            self.assertNotIn("blocked", d)
                        prefix = d["events"][:-1] if bad else d["events"]
                        self.assertLessEqual(len(prefix), len(full["events"]))
                        for first, other in zip(prefix, full["events"]):
                            self.assertEqual(
                                (first["op"], first["inputs"]),
                                (other["op"], other["inputs"]),
                            )
        self.assertEqual(totals, [12, 30, 10])


@unittest.skipUnless(importlib.util.find_spec("torch"), "install torch")
class LoopEvidence(unittest.TestCase):
    def test_zip_reset_and_true_recurrence(self):
        from nnde.trace import capture
        import torch
        from torch import nn

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.paths = nn.ModuleList(nn.ReLU() for _ in range(4))
                self.merge = nn.Linear(8, 2)
                self.seq = nn.ModuleList(nn.Sigmoid() for _ in range(3))

            def forward(self, items):
                outputs = []
                for item, func in zip(items, self.paths):
                    item = func(item)
                    outputs.append(item)
                h = self.merge(torch.cat(outputs, dim=-1))
                for j, (layer, bias) in enumerate(zip(self.seq, items)):
                    h = layer(h + bias)
                return h

        _, d = capture(Net(), ([torch.ones(1, 2) for _ in range(4)],))
        paths = [m["path"] for m in d["modules"]]
        self.assertEqual(
            {(paths[a], paths[b]) for a, b, _ in d["structureFlow"]["edges"]},
            {
                *(("paths." + str(i), "merge") for i in range(4)),
                ("merge", "seq.0"),
                ("seq.0", "seq.1"),
                ("seq.1", "seq.2"),
            },
        )
