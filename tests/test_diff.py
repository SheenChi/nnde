import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from torch import nn
import onnx
from onnx import helper as h, TensorProto as TP
from nnde.diff import measure, compare
from nnde import validate


class DiffTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.file = Path(temp.name) / "graph.onnx"

    def graph(self, ops, inputs, outputs, shape=(2, 4)):
        def port(name):
            return h.make_tensor_value_info(name, TP.FLOAT, shape)

        nodes = [
            h.make_node(op, ins, [out], name="op" + str(i))
            for i, (op, ins, out) in enumerate(ops)
        ]
        m = h.make_model(
            h.make_graph(
                nodes, "unknown", list(map(port, inputs)), list(map(port, outputs))
            ),
            ir_version=8,
            opset_imports=[h.make_opsetid("", 17)],
        )
        onnx.save(m, self.file)

    def test_full_not_preview(self):
        self.graph(
            [
                ("Relu", ["a"], "r"),
                ("Add", ["r", "b"], "sum"),
                ("Sigmoid", ["sum"], "s"),
            ],
            ["a", "b"],
            ["s"],
        )

        class Unseen(nn.Module):
            def forward(self, x, y):
                return (x.relu() - y).sigmoid()

        x = torch.ones(2, 4)
        y = torch.zeros_like(x)
        y[-1, -1] = 0.2
        d = compare(Unseen().eval(), (x, y), self.file, side=1)
        self.assertEqual(
            d["diff"]["first"], d["results"][0]
        )  # unmatched Sub/Add never guessed
        r = d["diff"]["rows"][-1]
        self.assertEqual((r["index"], r["bad"]), ([1, 3], 1))
        self.assertEqual(len(d["diff"]["rows"]), 4)
        validate(d)
        json.dumps(d, allow_nan=False)

    def test_branch_first_and_renaming(self):
        from examples.diff_example import make

        m, args = make()
        torch.onnx.export(m, args, self.file, opset_version=17, dynamo=False)
        d = compare(m, args, self.file)
        self.assertIsNone(d["diff"]["first"])
        with torch.no_grad():
            m.gate.bias.add_(0.25)
        dx = compare(m, args, self.file)["diff"]
        r = next(r for r in dx["rows"] if r["key"] == dx["first"])
        self.assertEqual(r["path"], "gate")
        self.assertAlmostEqual(r["maxAbs"], 0.25, places=5)
        self.assertGreater(len(dx["rows"]), 6)
        with self.assertRaises(ValueError):
            compare(m, args, self.file, atol=float("nan"))
        with self.assertRaises(ValueError):
            compare(m, args, self.file, limit_mib=1e-8)

    def test_input_order_and_inplace(self):
        self.graph([("Sub", ["l", "r"], "s"), ("Relu", ["s"], "o")], ["r", "l"], ["o"])

        class Model(nn.Module):
            def forward(self, a, b):
                return a.sub_(b).relu_()

        x = torch.tensor([[1.0, 2.0, 3.0, 4.0], [-1.0, 0.0, 0.0, -2.0]])
        y = torch.ones_like(x)
        old = x.clone()
        d = compare(Model().eval(), (x, y), self.file, input_names=["l", "r"])
        self.assertIsNone(d["diff"]["first"])
        self.assertEqual(d["diff"]["rows"][2]["other"]["stat"][0], -3)
        torch.testing.assert_close(x, old)
        with self.assertRaises(ValueError):
            compare(Model().eval(), (x, y), self.file, input_names=["r", "r"])

    def test_ambiguous_parallel_paths(self):
        self.graph(
            [("Relu", ["x"], "a"), ("Relu", ["x"], "b"), ("Add", ["a", "b"], "o")],
            ["x"],
            ["o"],
        )

        class Model(nn.Module):
            def forward(self, x):
                return x.relu() + x.relu()

        d = compare(Model().eval(), (torch.ones(2, 4),), self.file)
        self.assertEqual([r["method"] for r in d["diff"]["rows"]], ["input", "output"])
        self.assertIsNone(d["diff"]["first"])

    def test_metrics(self):
        def m(x, y):
            return measure(np.array(x), np.array(y), 1e-4, 1e-4)

        self.assertEqual(m([1.0], [1.0001])["status"], "ok")
        self.assertEqual(m([np.nan], [np.inf])["status"], "nonfinite")
        self.assertEqual(m([[1]], [1])["status"], "shape")
        self.assertEqual(m([2**60], [2**60 + 1])["maxAbs"], 1)
        self.assertEqual(m(1.0, 0.0)["index"], [])
        self.assertIsNone(m([0.0], [0.0])["cosine"])
        json.dumps(m([1.0], [np.nan]), allow_nan=False)
