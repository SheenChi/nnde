import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from nnde import validate
from nnde.forward import forward


class Branch(torch.nn.Module):
    config = SimpleNamespace(vocab_size=32)

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.empty(1, device="meta"))

    def forward(self, input_ids):
        v = input_ids.to("meta") * self.scale
        if v.sum() > 0:
            v = v[:, :4]
        if (v.mean() < 0).item():
            v = v[:, :2]
        return v.sin()


class Dynamic(unittest.TestCase):
    def run_trace(self, m=Branch, **kw):
        with patch("nnde.forward.instantiate", side_effect=lambda *_: (m(), [])):
            d = forward({}, "anonymous", **kw)
        validate(d)
        return d

    def test_predicates(self):
        self.assertFalse(self.run_trace()["results"])
        self.assertFalse(self.run_trace(decisions="0")["results"])
        for choices, width in [("00", 16), ("10", 4), ("01", 2)]:
            d = self.run_trace(decisions=choices)
            self.assertTrue(d["results"], d.get("failure") or d.get("blocked"))
            self.assertEqual(d["events"][-1]["outputs"][0]["shape"], [1, width])
            self.assertEqual(
                [int(a["value"]) for a in d["forward"]["assumptions"]],
                list(map(int, choices)),
            )
            d["forward"]["assumptions"][0]["value"] = 1
            with self.assertRaises(ValueError):
                validate(d)

    def test_indices(self):
        class Indexed(Branch):
            def forward(self, input_ids):
                return torch.where(input_ids % 2 == 0)[1]

        d = self.run_trace(Indexed)
        self.assertTrue(d["forward"]["controlRetry"]["accepted"])
        self.assertNotIn("assumptions", d["forward"])

    def test_topk(self):
        class Routed(Branch):
            def forward(self, input_ids):
                v = input_ids.to("meta") * self.scale
                return torch.where(v.reshape(4, 4).topk(2, dim=0).indices == 2)[0]

        self.assertFalse(self.run_trace(Routed)["results"])
        for mode, expected in [("compact", [4, 4, 0, 0]), ("spread", [2, 2, 2, 2])]:
            d = self.run_trace(Routed, scenario=mode)
            self.assertTrue(d["results"])
            r = d["forward"]["assumptions"][0]
            self.assertEqual(r["counts"], expected)
            r["counts"][0] += 1
            with self.assertRaises(ValueError):
                validate(d)

    def test_no_numeric_guess(self):
        class Numeric(Branch):
            def forward(self, input_ids):
                return input_ids[:, : int(self.scale.item())]

        d = self.run_trace(Numeric, decisions="1")
        self.assertFalse(d["results"])
        self.assertEqual(d["forward"]["decisionsUsed"], 0)
        for opts in [
            dict(scenario="auto"),
            dict(decisions="2"),
            dict(decisions="0" * 65),
        ]:
            with self.assertRaises(ValueError):
                self.run_trace(**opts)

    def test_no_hidden_mask_or_oversized_matrix(self):
        class Mask(Branch):
            def forward(self, input_ids):
                v = input_ids.to("meta") * self.scale
                return torch.nonzero(v > 0)

        class Huge(Branch):
            def forward(self, input_ids):
                return self.scale.expand(2048, 1024).topk(2).indices

        for model in [Mask, Huge]:
            d = self.run_trace(model, scenario="spread")
            self.assertFalse(d["results"])
            self.assertFalse(d["forward"]["assumptions"])
            self.assertTrue(d["modules"])

    def test_scatter_requires_unchanged_zero(self):
        class Scatter(Branch):
            def forward(self, input_ids):
                scores = input_ids.to("meta") * self.scale
                indices = scores.topk(2).indices
                base = torch.zeros(scores.shape, device="meta")
                base.add_(scores)
                return torch.nonzero(base.scatter(1, indices, 1))

        d = self.run_trace(Scatter, scenario="spread")
        self.assertFalse(d["results"])
        self.assertEqual(len(d["forward"]["assumptions"]), 1)
