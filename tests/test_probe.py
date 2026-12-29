import json, unittest
from unittest.mock import patch
from nnde.source_flow import graph
from nnde.probe import verify

SOURCE = """
import torch
from torch import nn
raise RuntimeError("no top-level statements")
class Novel(nn.Module):
    def __init__(self, hidden, labels):
        super().__init__()
        self.inlet=nn.Conv2d(2, hidden, 1, bias=False)
        self.pool=nn.AdaptiveAvgPool2d(1)
        self.tail=nn.Linear(hidden,labels,bias=False)
    def forward(self, arg):
        z=self.inlet(arg)
        return self.tail(self.pool(z).flatten(1))
"""


def case(source=SOURCE, change=False):
    shapes = {"inlet.weight": [4, 2, 1, 1], "tail.weight": [6, 5 if change else 4]}
    d = dict(
        repo="fixture/unknown",
        id="fixture/unknown",
        file="x.safetensors",
        format="safetensors",
        revision="a" * 40,
        audit=[],
        weights={k: dict(shape=v, dtype="F32") for k, v in shapes.items()},
    )
    docs = {
        "https://huggingface.co/fixture/unknown/raw/main/net.py": ("net.py", source)
    }
    return (
        graph(d, docs),
        d,
        docs,
        {
            "config.json": '{"input_shape":[2,17,17]}',
            "requirements.txt": "torch>=2.0\n--index-url https://invalid\n",
        },
    )


class AutoProbe(unittest.TestCase):
    def test_isolated(self):
        d = verify(*case())
        r = d["hf"]["probe"]
        self.assertEqual(r["status"], "ok", r)
        self.assertEqual(r["inputs"], [[1, 2, 17, 17]])
        self.assertEqual(r["matched"], 2)
        self.assertEqual(r["requirements"], ["torch>=2.0"])
        self.assertTrue(r["isolation"])
        self.assertEqual(r["functions"]["fn"], 0)
        self.assertEqual(r["functions"]["fp"], 0)
        self.assertGreater(r["functions"]["tp"], 3)

    def test_mismatch(self):
        d = verify(*case(change=True))
        self.assertIn(d["hf"]["probe"]["status"], ["mismatch", "constructor"])
        self.assertNotIn("comparison", d["hf"])
        self.assertTrue(d["results"])

    def test_import_rejected(self):
        d = verify(
            *case(
                SOURCE.replace(
                    "z=self.inlet(arg)", "import os\n        z=self.inlet(arg)"
                )
            )
        )
        self.assertEqual(d["hf"]["probe"]["status"], "dependency")
        self.assertNotIn("comparison", d["hf"])

    def test_failure_keeps_graph(self):
        with patch("nnde.probe.isolated", return_value=dict(status="isolation")):
            d = verify(*case())
            self.assertEqual(d["hf"]["probe"]["status"], "isolation")
            self.assertNotIn("comparison", d["hf"])
            self.assertTrue(d["results"])

    def test_retry(self):
        with patch(
            "nnde.probe.isolated",
            side_effect=[dict(status="dependency"), dict(status="timeout")],
        ) as call:
            d = verify(*case(), interpreters=["/a/python"])
            self.assertEqual(d["hf"]["probe"]["attempts"], ["dependency", "timeout"])
            self.assertNotIn("events", json.loads(call.call_args.args[0]))
            self.assertNotIn("comparison", d["hf"])

    def test_conflicting_versions_are_reported(self):
        d, data, s, metadata = case()
        metadata["requirements.txt"] = "torch==0.0.0"
        out = verify(d, data, s, metadata)["hf"]["probe"]
        self.assertEqual(out["status"], "ok", out)
        self.assertEqual(out["versionWarnings"], ["torch==0.0.0"])
