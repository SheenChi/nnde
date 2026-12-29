"""Config-only regressions with independent CPU shape and dependency checks."""

import gzip
import json
import unittest
import importlib.util
from pathlib import Path
from unittest.mock import patch

BASE = Path(__file__).parent / "baselines"


@unittest.skipUnless(
    importlib.util.find_spec("transformers") and importlib.util.find_spec("torch"),
    "install .[forward]",
)
class ModelOverlay(unittest.TestCase):
    def test_unseen_models(self):
        import torch, transformers
        from nnde import validate
        from nnde.forward import forward

        if (torch.__version__.split("+")[0], transformers.__version__) != (
            "2.8.0",
            "4.57.6",
        ):
            self.skipTest(
                "Pinned module paths and operator boundaries require torch 2.8.0, transformers 4.57.6"
            )
        with gzip.open(BASE / "overlay12.json.gz") as file:
            cases = json.load(file)
        self.assertEqual(len(cases), 12)
        for spec in cases.values():
            with self.subTest(repo=spec["repo"]), patch(
                "socket.socket.connect", side_effect=AssertionError
            ), patch(
                "transformers.PreTrainedModel.from_pretrained",
                side_effect=AssertionError,
            ):
                d = forward(
                    spec["config"],
                    "unseen/network",
                    preprocessor=spec.get("preprocessor"),
                )
                validate(d)
                f = d["forward"]
                if "original" in spec:
                    before = forward(spec["config"], "unknown", auto_controls=False)
                    self.assertEqual(
                        before["forward"]["rows"], spec["original"]["cpuPrefix"]
                    )
                    self.assertEqual(before["blocked"]["op"], spec["original"]["stop"])
                    if "controlRetry" in f:
                        self.assertTrue(f["controlRetry"]["accepted"])
                    else:
                        # A proven scalar can now resolve the original read
                        # without changing the synthetic input contract.
                        self.assertTrue(f["complete"])
                        self.assertFalse(f.get("assumptions"))
                        self.assertTrue(
                            any(
                                e.get("control", {}).get("kind") == "scalar"
                                for e in d["events"]
                            )
                        )
                        self.assertEqual(f["inputs"], before["forward"]["inputs"])
                        import verify_overlay_cpu as reference

                        reference.cases = {
                            "folded": dict(
                                spec, inputs=f["inputs"], cpuPrefix=f["rows"]
                            )
                        }
                        observed = reference.audit("folded", 421)
                        self.assertEqual(observed["rows"], len(f["rows"]))
                        # Retain the original, independently pinned explicit retry too.
                        d = forward(spec["config"], "unseen/network", symbolic=False)
                        validate(d)
                        f = d["forward"]
                        self.assertTrue(f["controlRetry"]["accepted"])
                    self.assertEqual(before["structureFlow"], d["structureFlow"])
                reg = spec["registered"]
                self.assertEqual(
                    [
                        [m[k] for k in ("path", "type", "parent")]
                        for m in d["modules"][: len(reg)]
                    ],
                    reg,
                )
                self.assertTrue(
                    all(
                        t["device"] == "meta"
                        for m in d["modules"]
                        for t in m["tensors"]
                        if not t["buffer"]
                    )
                )
                self.assertEqual(f["inputs"], spec["inputs"])
                self.assertEqual(f["rows"], spec["cpuPrefix"])
                self.assertEqual(f["complete"], spec["complete"])
                self.assertEqual(bool(d["results"]), f["complete"])
                if not f["complete"]:
                    self.assertEqual(d["blocked"]["event"], len(d["events"]) - 1)
                    self.assertEqual(d["events"][-1]["op"], spec["stop"])
                    self.assertFalse(d["events"][-1]["outputs"])
                    self.assertEqual(
                        sum(
                            c["parent"] == -1
                            and not c.get("attr")
                            and c.get("method") == "forward"
                            for c in d["calls"]
                        ),
                        1,
                    )
                edges = {(a, b) for a, b, l in d["structureFlow"]["edges"] if l > 0}
                self.assertFalse(set(map(tuple, spec["serial"])) - edges)
                # Unseen endpoints are frozen as hypotheses, never as CPU evidence.
                self.assertEqual(edges, {(a, b) for a, b, label in spec["edges"]})
                self.assertLessEqual(
                    {t for a, b, t in spec["edges"]}, {"direct", "indirect", "unseen"}
                )

    def test_unplannable_input(self):
        import torch
        from nnde import validate
        from nnde.forward import forward

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = type("Config", (), {})()
                self.layers = torch.nn.Sequential(torch.nn.ReLU(), torch.nn.Sigmoid())

            def forward(self, required_graph):
                return self.layers(required_graph)

        with patch("nnde.forward.instantiate", return_value=(Model(), "")):
            d = forward({}, "unseen/network")
        validate(d)
        self.assertTrue(d["registrationOnly"])
        self.assertFalse(d["forward"]["complete"])
        self.assertFalse(d["events"] or d["calls"] or d["results"])
        self.assertEqual(len(d["modules"]), 4)
        self.assertTrue(d["structureFlow"]["edges"])


@unittest.skipUnless(importlib.util.find_spec("torch"), "install torch")
class FaultBoundary(unittest.TestCase):
    def test_recovery_and_escaped_error(self):
        import torch
        from nnde.trace import capture

        class Retry(torch.nn.Module):
            def __init__(self, retry):
                super().__init__()
                self.retry = retry
                self.first = torch.nn.ReLU()
                self.tail = torch.nn.Sigmoid()

            def forward(self, x):
                x = self.first(x)
                try:
                    return x.view(7)
                except RuntimeError:
                    if not self.retry:
                        raise
                    return self.tail(x)

        for retry in (True, False):
            _, d = capture(
                Retry(retry), (torch.ones(3),), allow_partial=True, retain_failure=True
            )
            self.assertEqual(len(d["modules"]), 3)
            self.assertEqual(bool(d["results"]), retry)
            self.assertEqual("blocked" in d, not retry)
            self.assertEqual(
                [e["op"] for e in d["events"] if e["op"] == "view"],
                [] if retry else ["view"],
            )
            if not retry:
                self.assertEqual(d["blocked"]["reason"], "operator")
                self.assertFalse(d["events"][-1]["outputs"])

    def test_no_synthetic_failure_operation(self):
        import torch
        from nnde.trace import capture

        class Fail(torch.nn.Module):
            def forward(self, x):
                x = x.sin()
                raise ValueError("missing context")

        _, d = capture(
            Fail(), (torch.ones(3),), allow_partial=True, retain_failure=True
        )
        self.assertIn("missing context", d["failure"])
        self.assertNotIn("blocked", d)
        self.assertEqual(d["events"][-1]["op"], "sin")
        self.assertFalse(d["results"])

    def test_explicit_iteration_over_sequential(self):
        import torch
        from nnde.trace import capture

        class Parallel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bank = torch.nn.Sequential(torch.nn.ReLU(), torch.nn.Sigmoid())
                self.end = torch.nn.Identity()

            def forward(self, x):
                for layer, scale in zip(self.bank, (1.0, 2.0)):
                    if self.training:
                        continue
                    y = layer(x) * scale
                return self.end(y)

        _, d = capture(Parallel().eval(), (torch.ones(2),))
        names = [m["path"] for m in d["modules"]]
        self.assertEqual(
            [(names[a], names[b]) for a, b, l in d["structureFlow"]["edges"]],
            [("bank.1", "end")],
        )

    def test_separate_helper_outputs_and_merge(self):
        import torch
        from nnde.trace import capture

        class Pair(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(4, 4)
                self.b = torch.nn.Linear(4, 4)
                self.left = torch.nn.Sigmoid()
                self.right = torch.nn.Tanh()
                self.merge = torch.nn.ReLU()

            def transform(self, x, y):
                a = x.transpose(-1, -2)
                b = y.contiguous()
                return a, b

            def forward(self, x):
                a, b = self.transform(self.a(x), self.b(x))
                weights = torch.nn.functional.softmax(self.left(a), dim=-1)
                return self.merge(torch.bmm(weights, self.right(b)))

        _, d = capture(Pair(), (torch.randn(1, 4, 4),))
        names = [m["path"] for m in d["modules"]]
        self.assertEqual(
            {(names[a], names[b]) for a, b, _ in d["structureFlow"]["edges"]},
            {("a", "left"), ("b", "right"), ("left", "merge"), ("right", "merge")},
        )
