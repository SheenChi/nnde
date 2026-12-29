"""Independent, unnamed input and call-site contracts."""

from types import SimpleNamespace
from unittest import TestCase, skipUnless
from importlib.util import find_spec
from unittest.mock import patch


@skipUnless(find_spec("torch") and find_spec("transformers"), "requires forward extras")
class Contracts(TestCase):
    def test_inputs(self):
        import torch
        from nnde.forward import plan, UnsupportedInputs

        class Inputs(torch.nn.Module):
            dtype = torch.float32
            config = SimpleNamespace()

            def forward(self, pixel_values):
                pass

        m = Inputs()
        x, _ = plan(m, preprocessor=dict(size=dict(shortest_edge=48)))
        self.assertEqual(x["pixel_values"].shape, (1, 3, 48, 48))
        x, _ = plan(
            m,
            preprocessor=dict(do_center_crop=True, crop_size=dict(height=33, width=22)),
        )
        self.assertEqual(x["pixel_values"].shape, (1, 3, 33, 22))
        with self.assertRaises(UnsupportedInputs):
            plan(m, preprocessor=dict(size={"height": 47}))
        m.config = SimpleNamespace(num_frames=5, image_size=32)
        m.p = torch.nn.Conv3d(3, 8, 2)
        x, _ = plan(m)
        self.assertEqual(x["pixel_values"].shape, (1, 5, 3, 32, 32))

        class Audio(Inputs):
            config = SimpleNamespace(input_feat_per_channel=32, input_channels=2)

            def forward(self, input_features):
                pass

        x, _ = plan(Audio(), frames=51)
        self.assertEqual(x["input_features"].shape, (1, 51, 64))

    def test_no_fabricated_scalar(self):
        from nnde.forward import forward
        import torch

        class M(torch.nn.Module):
            config = SimpleNamespace(vocab_size=32)

            def forward(self, input_ids, attention_mask=None):
                # An unknown parameter cannot be reconstructed from token IDs.
                hidden = input_ids.to("meta") + self.offset
                if hidden.sum().item():
                    return hidden

            def __init__(self):
                super().__init__()
                self.offset = torch.nn.Parameter(torch.empty(1, device="meta"))

        with patch(
            "nnde.forward.instantiate", side_effect=lambda *_: (M(), [])
        ) as ctor:
            out = forward({}, "opaque")
        self.assertEqual(ctor.call_count, 2)
        self.assertFalse(out["forward"]["controlRetry"]["accepted"])
        self.assertFalse(out["results"])
        self.assertEqual(out["blocked"]["reason"], "value")

    def test_route_and_occurrence(self):
        import torch
        from nnde.trace import capture
        from torch import nn

        class Reuse(nn.Module):
            def __init__(self):
                super().__init__()
                self.first = nn.ReLU()
                self.items = nn.ModuleList([nn.Sigmoid(), nn.ReLU()])
                self.final = nn.Tanh()
                self.on = True

            def forward(self, x):
                if self.on:
                    x = self.first(x)
                x = self.items[0](x)
                x = self.items[-1](x)
                return self.first(self.final(x))

        _, d = capture(Reuse(), (torch.randn(2, 3),))
        sf = d["structureFlow"]
        self.assertEqual(sf["routes"][0]["sites"], [[1, 1], [3, 1], [4, 1], [5, 1]])
        self.assertEqual(sf["callEdges"][-1]["sites"], [[5, 1], [1, 2]])
        self.assertFalse(any(a == 1 and b == 5 for a, b, _ in sf["edges"]))

    def test_no_joining_distinct_invocations(self):
        import torch
        from nnde.trace import capture
        from torch import nn

        class Fan(nn.Module):
            def __init__(self):
                super().__init__()
                self.l = nn.ReLU()
                self.g = nn.ModuleList([nn.Sigmoid()])
                self.r = nn.Tanh()

            def forward(self, x):
                a = self.g[0](self.l(x))
                b = self.r(self.g[0](x))
                return a + b

        _, d = capture(Fan(), (torch.randn(2, 3),))
        self.assertFalse(d["structureFlow"].get("routes"))
        self.assertEqual(
            [r["sites"] for r in d["structureFlow"]["callEdges"]],
            [[[1, 1], [3, 1]], [[3, 2], [4, 1]]],
        )

    def test_unbound_definition_and_view(self):
        import torch
        from torch import nn
        from nnde.trace import capture

        class Branch(nn.Module):
            def __init__(self):
                super().__init__()
                self.dormant = nn.Sequential(nn.ReLU(), nn.Tanh())
                self.a = nn.ReLU()
                self.b = nn.Tanh()
                self.mix = nn.Sigmoid()

            def forward(self, x):
                t = self.a(x)
                other = self.b(x)
                return self.mix(torch.where(x > 0, t.view_as(other), other))

        _, d = capture(Branch(), (torch.randn(2, 3),))
        sf = d["structureFlow"]
        self.assertEqual([r[:2] for r in sf["localOnly"]], [[2, 3]])
        self.assertEqual({tuple(r[:2]) for r in sf["edges"]}, {(2, 3), (4, 6), (5, 6)})

    def test_local_wrapper_and_absent_argument(self):
        from nnde.trace import capture
        import torch
        from torch import nn

        class Cell(nn.Module):
            def __init__(self):
                super().__init__()
                self.f = nn.ReLU()
                self.g = nn.Tanh()
                self.side = nn.Sigmoid()

            def forward(self, x, aux=None):
                def adjust(y):
                    return y.transpose(0, 1).reshape(2, 3)

                z = self.g(adjust(self.f(x)))
                if aux is not None:
                    return self.side(z + aux)
                return z

        x = torch.ones(2, 3)
        _, absent = capture(Cell(), (x,))
        _, present = capture(Cell(), (x, x))
        self.assertEqual([r[:2] for r in absent["structureFlow"]["inactive"]], [[2, 3]])
        self.assertFalse(present["structureFlow"].get("inactive"))
        self.assertEqual(
            [r[:2] for r in present["structureFlow"]["edges"]], [[1, 2], [2, 3]]
        )

    def test_external_module_and_scalar_fill(self):
        import torch
        from torch import nn
        from nnde.forward import Controls, record

        extra = nn.Tanh()

        class Net(nn.Module):
            def forward(self, x):
                return extra(x.masked_fill(x > 0, torch.tensor(-5.0)))

        with Controls():
            d, rows = record(Net(), dict(x=torch.empty(2, 3, device="meta")))
        self.assertEqual(d["registeredCount"], 1)
        self.assertEqual(
            [m["type"] for m in d["modules"] if m.get("runtimeOnly")], ["Tanh"]
        )
        self.assertEqual(rows[-1]["outputs"], [[2, 3]])

    def test_legacy_empty_allocations(self):
        import torch
        from nnde.forward import EmptyParameters

        with torch.device("meta"), EmptyParameters() as mode:
            p = torch.nn.Parameter(torch.FloatTensor(128, 1024))
            self.assertTrue(p.is_meta)
            self.assertTrue(torch.Tensor(100).is_meta)
            self.assertEqual(2, mode.count)
            self.assertEqual(torch.tensor([3], device="cpu").item(), 3)
            self.assertFalse(torch.empty(10, dtype=torch.long, device="cpu").is_meta)
        self.assertFalse(torch.FloatTensor(1).is_meta)
