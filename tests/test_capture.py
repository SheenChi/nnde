import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch
from torch import nn

from nnde import explore, validate
from nnde.trace import capture, capture_script

ROOT = Path(__file__).resolve().parents[1]


class Tests(unittest.TestCase):
    def test_reference(self):
        from examples.networks import predict

        for name in ("conv", "transformer", "shared", "lstm"):
            with self.subTest(name=name):
                torch.manual_seed(9)
                expected = predict(name)
                torch.manual_seed(9)
                got, d = capture(predict, (name,))
                torch.testing.assert_close(expected, got)
                validate(d)
                self.assertTrue(d["results"][0])
                if name == "shared":
                    self.assertEqual(
                        [c["run"] for c in d["calls"] if c["name"] == "Linear"],
                        [1, 2, 3, 4, 5],
                    )
                if name == "conv":
                    self.assertTrue(
                        any(
                            e["op"] == "cat" and len(e["inputs"]) == 2
                            for e in d["events"]
                        )
                    )

    def test_two_inputs_meet_in_later_module(self):
        class TwoPaths(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(3, 3)

            def forward(self, x, *, skip):
                return self.proj(x) + skip

        m = TwoPaths()
        x, skip = torch.randn(2, 3), torch.ones(2, 3)
        value, data = capture(m, (x,), {"skip": skip})
        validate(data)
        torch.testing.assert_close(value, m(x, skip=skip))
        events = data["events"]
        inputs = [i for i, e in enumerate(events) if e["kind"] == "input"]
        self.assertEqual(inputs, [0, 1])
        self.assertTrue(all(events[i]["call"] == -1 for i in inputs))
        self.assertIn("1:0", events[-1]["inputs"])
        self.assertNotIn("1:0", [k for e in events[:-1] for k in e["inputs"]])

    def test_module_hierarchy_and_alias(self):
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(3, 3)
                self.alias = self.proj
                self.alternate = nn.Linear(3, 2)
                self.register_buffer("offset", torch.ones(3))

            def forward(self, x):
                return self.proj(self.alias(x)) + self.offset

        m = Block()
        _, d = capture(m, (torch.ones(1, 3),))
        modules = d["modules"]
        self.assertEqual([v["path"] for v in modules], ["", "proj", "alternate"])
        self.assertTrue(modules[0]["tensors"][0]["buffer"])
        self.assertEqual(modules[1]["config"]["in_features"], 3)
        self.assertEqual(modules[1]["tensors"][0]["shape"], [3, 3])
        self.assertEqual(modules[1]["aliases"], ["alias"])
        self.assertEqual(
            [v.get("module") for v in d["calls"] if v["kind"] == "module"], [0, 1, 1]
        )
        self.assertEqual(modules[2]["parent"], 0)

    def test_project_calls_inner_layer(self):
        with tempfile.TemporaryDirectory() as directory:
            entry = Path(directory) / "example.py"
            entry.write_text("""import torch
from torch import nn
network=nn.Sequential(nn.Linear(2,4),nn.Linear(4,5))
result=network[0](torch.ones(1,2))
""")
            data = capture_script(entry)
            self.assertEqual(
                [m["type"] for m in data["modules"]], ["Sequential", "Linear", "Linear"]
            )
            self.assertEqual(data["calls"][-1]["module"], 1)
            self.assertEqual(data["modules"][2]["config"]["out_features"], 5)

    def test_script(self):
        argv = sys.argv
        before = (torch.compile, torch.Tensor.numpy, torch.from_numpy, sys.getprofile())
        with redirect_stdout(io.StringIO()):
            d = capture_script(ROOT / "examples/project.py", ["11"], source=True)
        self.assertIs(argv, sys.argv)
        self.assertEqual(
            before,
            (torch.compile, torch.Tensor.numpy, torch.from_numpy, sys.getprofile()),
        )
        validate(d)
        self.assertEqual(d["events"][0]["outputs"][0]["shape"], [2, 11, 8])
        self.assertEqual(d["events"][-1]["op"], "normalize")
        self.assertTrue(d["events"][-1]["inputs"])
        self.assertTrue(d["lines"])
        modules = {c["name"] for c in d["calls"]}
        self.assertTrue({"Encoder", "Confidence", "Segmenter"} <= modules)

    def test_compiled_boundary(self):
        with tempfile.TemporaryDirectory() as t:
            entry = Path(t) / "compiled.py"
            entry.write_text("""import torch
seen = []
def backend(graph, inputs):
    seen.append(True)
    return graph.forward
@torch.compile(backend=backend)
def step(x):
    return 2 * x + 1
x = torch.arange(4)
y = step(x)
z = y - 1
assert seen and z.tolist() == [0, 2, 4, 6]
net = torch.nn.ReLU()
optimized = torch.compile(net, backend=backend)
assert isinstance(optimized, torch.nn.Module)
seen.clear()
result = optimized(z - 2)
assert seen and result.tolist() == [0, 0, 2, 4]
""")
            d = capture_script(entry)
            validate(d)
            self.assertEqual(
                [e["op"] for e in d["events"] if e["kind"] == "compiled"],
                ["step", "ReLU"],
            )
            compiled = next(i for i, e in enumerate(d["events"]) if e["op"] == "step")
            self.assertIn(f"{compiled}:0", d["events"][compiled + 1]["inputs"])

    def test_failure_restores(self):
        with tempfile.TemporaryDirectory() as t:
            test = Path(t) / "failure.py"
            test.write_text('raise RuntimeError("test")')
            before = (
                torch.compile,
                torch.Tensor.numpy,
                torch.from_numpy,
                sys.getprofile(),
                sys.argv,
                sys.path[:],
            )
            with self.assertRaises(RuntimeError):
                capture_script(test)
            self.assertEqual(
                before,
                (
                    torch.compile,
                    torch.Tensor.numpy,
                    torch.from_numpy,
                    sys.getprofile(),
                    sys.argv,
                    sys.path,
                ),
            )

    def test_values(self):
        x = torch.tensor([[float("nan"), 1, 3, float("inf")]])
        _, d = capture(lambda x: x.clone(), (x,))
        self.assertEqual(d["events"][-1]["outputs"][0]["stat"], [1, 3, 2, 2, 1])
        json.dumps(d, allow_nan=False)
        _, d = capture(lambda x: x.T, (torch.arange(120).reshape(10, 12),))
        self.assertEqual(d["events"][-1]["outputs"][0]["sample"][-1][-1], 119)
        _, d = capture(lambda x: x + 1, (x,), side=0)
        self.assertNotIn("values", d["events"][0]["outputs"][0])

    def test_model(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "view.html"
            net = nn.Linear(5, 4)
            x = torch.randn(2, 5)
            result = explore(net, x, output=f)
            torch.testing.assert_close(result, net(x))
            self.assertIn("Dataflow Explorer", f.read_text())
            self.assertNotIn("@@data@@", f.read_text())

    @unittest.skipUnless(
        importlib.util.find_spec("onnxruntime") and importlib.util.find_spec("onnx"),
        "optional ONNX",
    )
    def test_onnx(self):
        import os

        from examples.graph import create
        from nnde.onnx_io import read

        with tempfile.TemporaryDirectory() as t:
            old = os.getcwd()
            try:
                os.chdir(t)
                create()
                static = read("branch.onnx")
                validate(static)
                self.assertNotIn("values", static["events"][-1]["outputs"][0])
                d = read("branch.onnx", "branch.npz")
                validate(d)
                x = np.arange(-4, 4).reshape(2, 4)
                np.testing.assert_allclose(
                    d["events"][-1]["outputs"][0]["values"],
                    x + x.clip(0) / (1 + np.exp(-x)),
                    rtol=1e-6,
                )
            finally:
                os.chdir(old)
