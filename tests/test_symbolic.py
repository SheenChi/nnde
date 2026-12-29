"""Anonymous shape and control-flow tests. No external model code."""

import unittest
from unittest.mock import patch
from types import SimpleNamespace
import torch
from nnde import validate
from nnde.forward import forward


class Anonymous(torch.nn.Module):
    config = SimpleNamespace(vocab_size=128)

    def __init__(self):
        super().__init__()
        self.unknown = torch.nn.Parameter(torch.empty(1, device="meta"))

    def forward(self, input_ids):
        return self.apply_rule(input_ids.to("meta") + self.unknown)


def run(rule, **opts):
    class Model(Anonymous):
        apply_rule = staticmethod(rule)

    with patch("nnde.forward.instantiate", side_effect=lambda *_: (Model(), [])):
        d = forward({}, "anonymous", **opts)
        validate(d)
        return d


class Symbolic(unittest.TestCase):
    def test_proven_before_assumed(self):
        def rule(x):
            pos = torch.arange(3, x.shape[1] + 3, device=x.device)
            size = (pos[-1] + 1 - 3) // 2
            if size > 4:
                x = x[:, : size.item()]
            return x[:, 1:] if x.sum() > 0 else x

        d = run(rule, decisions="1")
        self.assertTrue(d["results"])
        self.assertEqual(d["events"][-1]["outputs"][0]["shape"], [1, 7])
        self.assertEqual(d["forward"]["decisionsUsed"], 1)
        self.assertEqual(
            [e["control"]["value"] for e in d["events"] if "control" in e], [True, 8]
        )

    def test_dynamic_mask_and_index(self):
        def rule(x):
            idx = torch.arange(x.size(-1), device=x.device)
            mask = idx % 3 == 0
            return x[:, mask], torch.nonzero(mask)

        d = run(rule)
        self.assertTrue(d["results"], d.get("blocked"))
        self.assertFalse(d["forward"].get("assumptions"))
        self.assertEqual(
            [e["control"]["selected"] for e in d["events"] if "control" in e], [6, 6]
        )

    def test_stale_view_is_unknown(self):
        def rule(x):
            idx = torch.arange(x.size(-1), device=x.device)
            v = idx[-1]
            idx.add_(5)
            return x[:, : v.item()]

        self.assertFalse(run(rule)["results"])

    def test_known_argmax(self):
        def rule(x):
            cols = torch.arange(x.size(-1), device=x.device)
            return x[:, : (cols.argmax().item())]

        d = run(rule, scenario="compact")
        self.assertTrue(d["results"])
        self.assertEqual(d["forward"]["assumptions"], [])
        self.assertEqual(d["events"][-1]["outputs"][0]["shape"], [1, 15])

    def test_excluded_and_capacity(self):
        def rule(x):
            s = x.reshape(8, 2)
            i = s.argmax(1, keepdim=True)
            j = s.scatter(1, i, -torch.inf).max(1, keepdim=True).indices
            chosen = torch.nn.functional.one_hot(i.flatten(), 2)
            keep = chosen * (chosen.cumsum(0) <= 3)
            return torch.nonzero(keep), torch.nonzero(i == j)

        self.assertFalse(run(rule)["results"])
        for mode, n in [("spread", 6), ("compact", 3)]:
            d = run(rule, scenario=mode)
            self.assertTrue(d["results"])
            self.assertEqual(d["forward"]["assumptions"][1]["excluded"], 8)
            self.assertEqual(d["events"][-1]["outputs"][0]["shape"], [0, 2])
            cap = next(e["control"] for e in d["events"] if "control" in e)
            self.assertEqual((cap["total"], cap["selected"]), (8, n))
            cap["dropped"] = 0
            with self.assertRaises(ValueError):
                validate(d)

    def test_no_guess_and_budget(self):
        def rule(x):
            return torch.nonzero(x > 0)

        self.assertFalse(run(rule, scenario="compact")["results"])

        def huge(x):
            return x[:, : torch.arange(2**25, device=x.device)[-1].item()]

        self.assertFalse(run(huge)["results"])

    def test_masked_selection(self):
        def rule(x):
            s = x.reshape(8, 2)
            mask = torch.arange(2, device=x.device) == 0
            return s.masked_fill(mask, -torch.inf).argmax(dim=-1)

        d = run(rule, scenario="compact")
        self.assertTrue(d["results"])
        self.assertEqual(d["forward"]["assumptions"][0]["counts"], [0, 8])

    def test_fully_masked_is_not_a_distribution(self):
        def rule(x):
            return x.masked_fill(
                torch.arange(x.size(1), device=x.device) >= 0, -torch.inf
            ).argmax(-1)

        d = run(rule, scenario="spread")
        self.assertFalse(d["results"])
        self.assertEqual(d["forward"]["assumptions"], [])
