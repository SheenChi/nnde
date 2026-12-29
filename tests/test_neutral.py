"""Metamorphic tests: vary real Python definitions, not just a trace title."""

import importlib.util
import random
import tempfile
import unittest
from pathlib import Path

MODEL = """
import torch
from torch import nn
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Linear(8,8)
        self.left=nn.ReLU()
        self.right=nn.Sigmoid()
        self.bank=nn.ModuleList([nn.Tanh(),nn.Softplus()])
        self.parts=nn.ModuleDict({'port':nn.Linear(8,8)})
        self.tail=nn.Linear(8,4)
        self.inactive=nn.Identity()
    def forward(self,sample):
        base=self.stem(sample)
        pair=(self.left(base),self.right(base))
        first=self.bank[0](pair[0])
        second=self.bank[1](pair[1])
        alias=self.parts
        mixed=self.parts['port'](first+second+base)
        if self.training:
            return self.inactive(mixed)
        return self.tail(mixed)
"""


def variants():
    import re, torch
    from nnde.trace import capture

    with tempfile.TemporaryDirectory() as temp:
        for seed in range(7):
            words = "Net stem left right bank parts port tail inactive sample base pair first second alias mixed".split()
            rng = random.Random(seed)
            replacements = (
                {k: "v%09x" % rng.getrandbits(36) for k in words} if seed else {}
            )
            if seed == 1:
                replacements.update(
                    left="lm_head",
                    right="router",
                    bank="experts",
                    parts="decoder",
                    tail="embed_tokens",
                    inactive="attention",
                )
            text = re.sub(
                r"\b\w+\b", lambda match: replacements.get(match[0], match[0]), MODEL
            )
            path = Path(temp) / f"case{seed}.py"
            path.write_text(text)
            spec = importlib.util.spec_from_file_location(f"case{seed}", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            torch.manual_seed(527)
            model = getattr(mod, replacements.get("Net", "Net"))().eval()
            x = torch.randn(2, 8)
            with torch.no_grad():
                out, d = capture(model, (x,), side=0, root=temp)
                yield out, d


@unittest.skipUnless(importlib.util.find_spec("torch"), "install torch")
class Neutrality(unittest.TestCase):
    def test_rename(self):
        reference = None
        for out, d in variants():
            self.assertEqual(
                {(a, b) for a, b, _ in d["structureFlow"]["edges"]},
                {(1, 2), (1, 3), (2, 5), (3, 6), (1, 8), (5, 8), (6, 8), (8, 9)},
            )
            graph = (
                [m["parent"] for m in d["modules"]],
                d["structureFlow"],
                [(c["parent"], c.get("module")) for c in d["calls"]],
                [
                    (e["op"], e["inputs"], [t["shape"] for t in e["outputs"]])
                    for e in d["events"]
                ],
                d["results"],
                out.tolist(),
            )
            self.assertEqual(len(d["modules"]), 11)
            if reference is None:
                reference = graph
            self.assertEqual(reference, graph)

    def test_alias_is_one_identity(self):
        import torch
        from nnde.trace import capture

        class Shared(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(2, 2)
                self.b = self.a
                self.c = torch.nn.Tanh()
                self.d = torch.nn.ReLU()

            def forward(self, x):
                return self.a(self.c(x)) + self.d(self.b(x))

        _, d = capture(Shared(), (torch.ones(1, 2),))
        self.assertEqual(d["modules"][1]["aliases"], ["b"])
        self.assertEqual(d["structureFlow"]["edges"], [])

    def test_alias_write_marked(self):
        import torch
        from nnde.trace import capture

        def mutate(x):
            y = x.view(-1)
            x.add_(1)
            return y + y

        _, d = capture(mutate, (torch.ones(1, 2),))
        self.assertEqual(d["events"][-1]["storageInputs"], [1])
        self.assertEqual(d["events"][-1]["inputs"][0], d["events"][-1]["inputs"][2])


@unittest.skipUnless(importlib.util.find_spec("torch"), "install torch")
class Containers(unittest.TestCase):
    def test_inherited_and_overridden_iteration(self):
        import torch
        from torch import nn
        from nnde.trace import capture

        class Same(nn.Sequential):
            pass

        class Different(nn.Sequential):
            def forward(self, x):
                return self[1](x) + self[0](x)

        class Branch(nn.ModuleDict):
            def forward(self, x):
                ports = [x]
                for key, transform in self.items():
                    ports.append(transform(torch.cat(ports, 1)))
                return torch.cat(ports, 1)

        d0 = Same(nn.Identity(), nn.ReLU())
        d1 = Different(nn.Sigmoid(), nn.ReLU())
        d2 = Branch({"a": nn.Tanh(), "b": nn.Sigmoid(), "c": nn.ReLU()})
        for model, want in [
            (d0, {(1, 2)}),
            (d1, set()),
            (d2, {(1, 2), (1, 3), (2, 3)}),
        ]:
            _, d = capture(model, (torch.ones(1, 2),))
            self.assertEqual(
                {tuple(row[:2]) for row in d["structureFlow"]["edges"]}, want
            )
            self.assertEqual(set(d["moduleReturns"]), set(range(len(d["modules"]))))

    def test_inactive_edges_are_not_unconditional(self):
        import torch
        from nnde.trace import capture

        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.first = torch.nn.ReLU()
                self.last = torch.nn.Sigmoid()
                self.choose = False

            def forward(self, x):
                x = self.first(x)
                if self.choose:
                    return self.last(x)
                return x

        _, d = capture(Net(), (torch.ones(1, 3),))
        self.assertTrue(d["structureFlow"]["edges"])
        self.assertEqual(d["structureFlow"]["edges"], d["structureFlow"]["inactive"])
        self.assertNotIn(2, d["moduleReturns"])
