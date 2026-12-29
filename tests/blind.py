"""Offline, seeded challenge. Run after freezing the engine. No pretrained weights."""

from contextlib import ExitStack
from pathlib import Path
from collections import Counter
from unittest.mock import patch
import inspect, sys, json, hashlib, random, weakref, gc
import torch
from torch.utils._pytree import tree_leaves
from torch.utils._python_dispatch import TorchDispatchMode
import torchvision
from torchvision import models
from nnde.trace import capture
from nnde import build, validate
from test_neutral import variants

# One common input contract. The test list never ships in the runtime.
POOL = "shufflenet_v2_x0_5 squeezenet1_1 regnet_x_400mf mnasnet0_5 efficientnet_b0 convnext_tiny densenet121 alexnet".split()


def digest():
    base = Path(__file__).resolve().parents[1] / "nnde"
    h = hashlib.sha256()
    for path in sorted(base.rglob("*")):
        if path.is_file() and path.suffix in (".py", ".js", ".css", ".html"):
            h.update(
                path.relative_to(base).as_posix().encode() + b"\0" + path.read_bytes()
            )
    return h.hexdigest()


def leaves(x):
    return [x for x in tree_leaves(x) if torch.is_tensor(x)]


class Reference(TorchDispatchMode):
    """Independent weak-object observation, no use of NNDE events or paths."""

    def __init__(self, x):
        self.refs = {id(x): (weakref.ref(x), "0:0")}
        self.producers = {}
        self.ops = []
        self.called = set()
        self.direct = set()
        self.ancestors = set()
        self.reg = []

    def get(self, table, x, default=None):
        row = table.get(id(x))
        return row[1] if row and row[0]() is x else default

    def sources(self, x):
        return set().union(*(self.get(self.producers, t, set()) for t in leaves(x)))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        tokens = [k for t in leaves((args, kwargs)) if (k := self.get(self.refs, t))]
        seen = self.sources((args, kwargs))
        out = func(*args, **(kwargs or {}))
        self.ops.append(
            (
                str(func).removeprefix("aten.").removesuffix(".default"),
                tokens,
                [list(t.shape) for t in leaves(out)],
            )
        )
        for j, t in enumerate(leaves(out)):
            self.refs[id(t)] = (weakref.ref(t), f"{len(self.ops)}:{j}")
            self.producers[id(t)] = (weakref.ref(t), seen)
        return out

    def before(self, i):
        def hook(m, args, kwargs):
            self.called.add(i)
            for a in self.sources((args, kwargs)):
                if a != i:
                    self.direct.add((a, i))

        return hook

    def after(self, i):
        def hook(m, args, kwargs, output):
            for t in leaves(output):
                ancestors = self.sources(t)
                active = {k for k in ancestors if self.reg[k][2] != self.reg[i][2]}
                self.producers[id(t)] = (weakref.ref(t), active | {i})

        return hook

    def observe(self, model, x):
        ids = {}
        with ExitStack() as stack:
            for i, (path, m) in enumerate(model.named_modules()):
                ids[path] = i
                self.reg.append(
                    (
                        path,
                        type(m).__name__,
                        ids[path.rpartition(".")[0]] if path else -1,
                    )
                )
                stack.enter_context(
                    m.register_forward_pre_hook(self.before(i), with_kwargs=True)
                )
                stack.enter_context(
                    m.register_forward_hook(self.after(i), with_kwargs=True)
                )
            with self:
                return model(x)


def registration(d):
    return [(m["path"], m["type"], m["parent"]) for m in d["modules"]]


def opaque(d, code):
    # Strip semantic identifiers from the UI. Keep collection indices as ordinals.
    import copy

    d = copy.deepcopy(d)
    names = {}
    types = {}
    for i, m in enumerate(d["modules"]):
        leaf = m["name"]
        m["name"] = leaf if leaf.isdecimal() or not leaf else f"u{i}"
        m["path"] = ".".join(
            filter(
                None,
                (
                    d["modules"][m["parent"]]["path"] if m["parent"] >= 0 else "",
                    m["name"],
                ),
            )
        )
        m["aliases"] = [f"alt{i}_{k}" for k, _ in enumerate(m.get("aliases", []))]
        m["type"] = types.setdefault(m["type"], f"Unit{len(types)}")
        for j, t in enumerate(m["tensors"]):
            t["name"] = f"p{j}"
    for c in d["calls"]:
        c.update(
            name=types.setdefault(c["name"], f"Unit{len(types)}"),
            attr=d["modules"][c["module"]]["path"] if "module" in c else "",
            file="unit.py",
        )
    for e in d["events"]:
        e["src"][0] = "unit.py"
        for j, w in enumerate(e.get("weights", [])):
            w[0] = f"p{j}"
    d.update(name=code, names={}, lines={})
    return d


@torch.no_grad()
def challenge(name, code):
    torch.manual_seed(37)
    model = models.get_model(name, weights=None).eval()
    x = torch.randn(1, 3, 224, 224)
    obs = Reference(x)
    expected = obs.observe(model, x)
    root = Path(inspect.getfile(type(model))).parent
    result, d = capture(model, (x,), side=0, root=root)
    validate(d)
    assert registration(d) == obs.reg
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert d["results"] == [obs.get(obs.refs, t) for t in leaves(expected)]
    # Storage relations are distinct from the positional argument list.
    actual = [
        (
            e["op"],
            [
                k
                for j, k in enumerate(e["inputs"])
                if j not in e.get("storageInputs", [])
            ],
            [t["shape"] for t in e["outputs"]],
        )
        for e in d["events"][1:]
    ]
    if actual != obs.ops:
        mismatch = next(
            (i for i, (a, b) in enumerate(zip(actual, obs.ops)) if a != b), None
        )
        raise AssertionError(
            (
                len(actual),
                len(obs.ops),
                mismatch,
                None if mismatch is None else (actual[mismatch], obs.ops[mismatch]),
            )
        )
    # A Python hook raises before the next operation. The structural record must survive.
    cut = max(1, len(obs.called) // 2)
    count = 0

    def fault(*args):
        nonlocal count
        count += 1
        if count == cut:
            raise RuntimeError("controlled stop")

    with ExitStack() as stack:
        for m in model.modules():
            stack.enter_context(m.register_forward_hook(fault))
        _, p = capture(
            model, (x,), side=0, root=root, allow_partial=True, retain_failure=True
        )
    validate(p)
    assert registration(p) == obs.reg and p["structureFlow"] == d["structureFlow"]
    assert not p["results"] and "controlled stop" in p["failure"]
    assert p["events"] == d["events"][: len(p["events"])]
    hints = {(a, b) for a, b, _ in d["structureFlow"]["edges"]}
    same = lambda edge: obs.reg[edge[0]][2] == obs.reg[edge[1]][2]
    direct = set(filter(same, obs.direct))
    inactive = {(a, b) for a, b, _ in d["structureFlow"].get("inactive", [])}
    guessed = set(filter(same, hints - inactive))
    missing = sorted(direct - guessed)
    unsupported = sorted(guessed - direct)
    stats = dict(
        model=name,
        code=code,
        registered=len(obs.reg),
        ops=len(actual),
        reads=sum(len(r[1]) for r in actual),
        cutOps=len(p["events"]) - 1,
        static=len(hints),
        inactive=sorted(inactive),
        siblings=len(direct),
        matched=len(direct & guessed),
        missed=missing,
        unconfirmed=unsupported,
    )
    d["name"] = code + " · " + name
    return stats, [opaque(d, code), opaque(p, code + " · 50%"), d]


def run(output, seed, count):
    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=True)
    freeze = digest()
    cases = random.Random(seed).sample(POOL, count)
    report = dict(
        seed=seed,
        engine=freeze,
        torch=torch.__version__,
        vision=torchvision.__version__,
        cases=[],
    )
    docs = []
    print("freeze", freeze, flush=True)
    with patch(
        "socket.socket.connect", side_effect=AssertionError("unexpected network")
    ):
        for i, name in enumerate(cases):
            code = f"Blind-{i+1:02}"
            try:
                stats, records = challenge(name, code)
                docs.extend(records)
                print(
                    code,
                    name,
                    {k: len(v) if isinstance(v, list) else v for k, v in stats.items()},
                    flush=True,
                )
            except Exception as exc:
                stats = dict(code=code, model=name, error=repr(exc))
                print(stats, flush=True)
            report["cases"].append(stats)
            (output / "results.json").write_text(json.dumps(report, indent=2))
            gc.collect()
    assert digest() == freeze
    docs.extend(d for _, d in variants())
    build(docs[0], output / "blind.html", examples=docs[1:])
    assert len(docs) == 3 * count + 7, "See results.json for all failures"


if __name__ == "__main__":
    run(
        Path(sys.argv[1]),
        int(sys.argv[2]),
        int(sys.argv[3]) if len(sys.argv) > 3 else 5,
    )
