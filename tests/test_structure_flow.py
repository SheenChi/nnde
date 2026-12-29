"""Blind, offline checks of inferred edges versus actual tensor evidence."""

import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("torch"), "install torch")
class StructureTest(unittest.TestCase):
    def capture(self, module):
        import torch
        from nnde.trace import capture
        from nnde import validate

        _, trace = capture(module, (torch.randn(2, 4),))
        validate(trace)
        hints = trace["structureFlow"]
        names = [m["path"] for m in trace["modules"]]
        edges = {(names[a], names[b]) for a, b, line in hints["edges"] if line > 0}
        return trace, edges

    def test_parallel_and_carried_state(self):
        import torch.nn as nn

        class Unknown(nn.Module):
            def __init__(self):
                super().__init__()
                self.input_layer = nn.Linear(4, 4)
                self.stages = nn.ModuleList(nn.Linear(4, 4) for _ in range(5))
                self.forks = nn.ModuleList(nn.Linear(4, 4) for _ in range(5))
                self.tail = nn.Sigmoid()
                self.spare = nn.ReLU()

            def forward(self, x):
                x = self.input_layer(x)
                for item in self.stages:
                    x = item(x)
                for item in self.forks:
                    y = item(x)
                return self.tail(y)

        d, actual = self.capture(Unknown())
        expected = {("input_layer", "stages.0"), ("forks.4", "tail")}
        expected.update((f"stages.{i}", f"stages.{i+1}") for i in range(4))
        expected.update(("stages.4", f"forks.{i}") for i in range(5))
        self.assertEqual(actual, expected)
        spare = next(i for i, m in enumerate(d["modules"]) if m["path"] == "spare")
        self.assertNotIn(spare, d["structureFlow"]["referenced"])

    def test_unselected_path_is_not_a_tensor(self):
        import torch.nn as nn

        class Unseen(nn.Module):
            def __init__(self):
                super().__init__()
                self.project = nn.Linear(4, 4)
                self.other = nn.Linear(4, 4)
                self.auxiliary = nn.Sigmoid()
                self.choice = False

            def forward(self, x):
                y = self.project(x)
                if self.choice:
                    return self.auxiliary(self.other(y))
                return y

        model = Unseen()
        d, hints = self.capture(model)
        self.assertEqual(hints, {("project", "other"), ("other", "auxiliary")})
        self.assertFalse(
            any(c.get("attr") in ("other", "auxiliary") for c in d["calls"])
        )
        with patch("nnde.static_flow._definition", return_value=None):
            bare, empty = self.capture(model)
        self.assertFalse(empty)
        self.assertEqual(d["results"], bare["results"])

        def graph(record):
            return [
                (e["op"], e["inputs"], [t["shape"] for t in e["outputs"]])
                for e in record["events"]
            ]

        self.assertEqual(graph(d), graph(bare))

    def test_reused_object_cannot_bridge_branches(self):
        import torch.nn as nn

        class Reuse(nn.Module):
            def __init__(self):
                super().__init__()
                self.first = nn.Linear(4, 4)
                self.shared = nn.ReLU()
                self.last = nn.Linear(4, 4)

            def forward(self, x):
                a = self.shared(self.first(x))
                b = self.last(self.shared(x))
                return a + b

        d, hints = self.capture(Reuse())
        self.assertFalse(hints)
        self.assertEqual(sum(c.get("attr") == "shared" for c in d["calls"]), 2)

    def test_sequential_versus_shape_only_reference(self):
        import torch.nn as nn

        class Future(nn.Module):
            def __init__(self):
                super().__init__()
                self.probe = nn.Linear(4, 4)
                self.post = nn.Sequential(nn.ReLU(), nn.Linear(4, 4), nn.Tanh())

            def forward(self, x):
                z = self.probe(x)
                return self.post(x[: z.shape[0]])

        _, hints = self.capture(Future())
        self.assertEqual(hints, {("post.0", "post.1"), ("post.1", "post.2")})
