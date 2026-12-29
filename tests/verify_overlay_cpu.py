"""Independent CPU reference for NNDE. Never imports nnde or calls a checkpoint loader."""

import os

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
from copy import deepcopy
import json, sys, weakref, inspect, traceback
from pathlib import Path
from contextlib import nullcontext, ExitStack
import torch, transformers as hf
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves
from accelerate import init_empty_weights

torch.set_num_threads(4)


def tensors(x):
    return [t for t in tree_leaves(x) if torch.is_tensor(t)]


def shapes(x):
    return [list(t.shape) for t in tensors(x)]


class Observe(TorchDispatchMode):
    def __init__(self, policy=None):
        self.policy = policy
        self.routes = []
        self.filters = []
        self.table = {}
        self.ops = 0

    def lineage(self, args):
        a = b = 0
        for t in tensors(args):
            obj = self.table.get(id(t))
            if obj and obj[0]() is t:
                a |= obj[1]
                b |= obj[2]
        return a, b

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        a, b = self.lineage((args, kwargs))
        y = func(*args, **(kwargs or {}))
        ops = torch.ops.aten
        if (
            self.policy
            and func in (ops.topk.default, ops.argmax.default, ops.max.dim)
            and args[0].is_floating_point()
        ):
            # Native reductions on a strictly ordered score fixture. Preserve
            # negative infinity masks in the real scores for repeated selection.
            x = args[0]
            top = func is ops.topk.default
            pos = 2 if top else 1
            dim = args[pos] if len(args) > pos else (-1 if top else None)
            axis = 0 if dim is None else dim % x.ndim
            flat = x.flatten() if dim is None else x
            width = flat.shape[axis]
            rows = flat.numel() // width
            k = args[1] if top else 1
            scores = torch.arange(width, 0, -1).float().expand(rows, -1).clone()
            if self.policy == "spread":
                for i in range(rows):
                    scores[i] = scores[i].roll(i * k)
            scores = (
                scores.reshape(flat.movedim(axis, -1).shape)
                .movedim(-1, axis)
                .reshape(x.shape)
            )
            scores.masked_fill_(x.isneginf(), -torch.inf)
            result = func(scores, *args[1:], **(kwargs or {}))
            if func is ops.argmax.default:
                idx = y = result
            else:
                idx = result[1]
                values = x.gather(
                    axis, idx if idx.ndim == x.ndim else idx.unsqueeze(axis)
                )
                y = values.reshape(y[0].shape), idx
            self.routes.append(torch.bincount(idx.flatten(), minlength=width).tolist())
        if self.policy and func is ops.mul.Tensor:
            for data, mask in (args[:2], args[1::-1]):
                if (
                    torch.is_tensor(mask)
                    and torch.is_tensor(data)
                    and mask.dtype == torch.bool
                    and data.dtype in (torch.int64, torch.int32)
                    and data.shape == mask.shape
                    and data.ndim > 1
                    and ((data == 0) | (data == 1)).all()
                ):
                    self.filters.append([int(data.sum()), int(y.sum())])
                    break
        self.ops += 1
        for t in tensors(y):
            self.table[id(t)] = (weakref.ref(t), a, b)
        return y


@torch.no_grad()
def audit(name, seed):
    spec = cases[name]
    f = dict(
        rows=spec["cpuPrefix"],
        inputs=spec["inputs"],
        parameters=spec["parameters"],
        model=spec["model"],
    )
    d = dict(
        modules=[
            dict(path=path, type=kind, parent=parent)
            for path, kind, parent in spec["registered"]
        ],
        structureFlow=dict(edges=spec["edges"]),
    )
    if "missed" in spec:
        cfg = getattr(hf, f["model"]).config_class.from_dict(deepcopy(spec["config"]))

        def eager(c):
            c._attn_implementation = "eager"
            for v in vars(c).values():
                if isinstance(v, hf.PretrainedConfig):
                    eager(v)

        eager(cfg)
    else:
        cfg = hf.AutoConfig.for_model(**spec["config"])
        cfg._attn_implementation = "eager"
    torch.manual_seed(seed)
    big = f["parameters"] > 300_000_000
    # No parameter special cases. Large models use contiguous, offset views
    # into a single random pool. No claim of identical predictions or routing.
    with init_empty_weights(include_buffers=False) if big else nullcontext():
        model = getattr(hf, f["model"])(cfg).eval()
    if big:
        span = max(t.numel() for t in model.parameters()) + 2**22
        pool = torch.empty(span).normal_(0, 0.018)
        memo = {}
        for mod in model.modules():
            for k, t in mod.named_parameters(recurse=False, remove_duplicate=False):
                if id(t) not in memo:
                    offset = int(torch.randint(span - t.numel() + 1, (1,)))
                    v = pool[offset : offset + t.numel()].view(t.shape)
                    memo[id(t)] = (t, torch.nn.Parameter(v, requires_grad=False))
                setattr(mod, k, memo[id(t)][1])
        model.tie_weights()
    elif "missed" in spec:
        model.float()
    print(
        name,
        "parameters",
        sum(t.numel() for t in model.parameters()),
        "pool",
        big,
        flush=True,
    )
    kw = {}
    for k, ds in f["inputs"].items():
        if k == "position_ids":
            kw[k] = torch.arange(ds[-1])[None, :]
        elif k.endswith("_ids"):
            vals = list(range(1, ds[-1] + 1))
            if k.startswith("decoder_"):
                vals = [cfg.decoder_start_token_id or 0] + vals[:-1]
            if k == "input_ids" and (count := spec.get("imageTokens")):
                vals = (
                    vals[:2]
                    + [cfg.image_token_id] * count
                    + vals[2 : len(vals) - count]
                )
            kw[k] = torch.tensor([vals])
        elif "mask" in k:
            kw[k] = torch.ones(ds, dtype=torch.long)
        else:
            kw[k] = torch.ones(ds) if len(ds) == 5 else torch.zeros(ds)
    if "use_cache" in inspect.signature(model.forward).parameters:
        kw["use_cache"] = False
    ms = d["modules"]
    ids = {m["path"]: i for i, m in enumerate(ms)}
    reg = {n: type(m).__name__ for n, m in model.named_modules()}
    assert [(m["path"], m["type"]) for m in ms[: len(reg)]] == list(reg.items())
    ms = ms[: len(reg)]
    ids = {m["path"]: i for i, m in enumerate(ms)}
    assert all(
        (m["parent"] == -1 and not m["path"])
        or ids[m["path"].rpartition(".")[0]] == m["parent"]
        for m in ms
    )
    peers = {}
    for i, m in enumerate(ms):
        peers[m["parent"]] = peers.get(m["parent"], 0) | (1 << i)
    rows = []
    obs = Observe(spec.get("policy"))
    inputs = {}
    calls = set()

    def pre(i):
        def enter(m, args, kw):
            calls.add(i)
            a, b = obs.lineage((args, kw))
            x, y = inputs.get(i, (0, 0))
            inputs[i] = x | a, y | b

        return enter

    def post(i):
        def leave(m, args, kw, out):
            rows.append(
                dict(
                    path=ms[i]["path"],
                    kind=type(m).__name__,
                    inputs=shapes((args, kw)),
                    outputs=shapes(out),
                )
            )
            for t in tensors(out):
                a, b = obs.lineage(t)
                obs.table[id(t)] = (
                    weakref.ref(t),
                    a | (1 << i),
                    (b & ~peers[ms[i]["parent"]]) | (1 << i),
                )

        return leave

    registered_ids = {id(mod) for mod in model.modules()}
    external = {}

    def observe_external(mod, inputs):
        if id(mod) not in registered_ids:
            external[id(mod)] = (mod, type(mod).__name__)

    with ExitStack() as stack:
        stack.enter_context(
            torch.nn.modules.module.register_module_forward_pre_hook(observe_external)
        )
        for n, m in model.named_modules():
            stack.enter_context(
                m.register_forward_pre_hook(pre(ids[n]), with_kwargs=True)
            )
            stack.enter_context(m.register_forward_hook(post(ids[n]), with_kwargs=True))
        with obs:
            out = model(**kw)

    def relation(a, b):
        if a not in calls or b not in calls:
            return "unseen"
        x, y = inputs[b]
        if y >> a & 1:
            return "direct"
        if x >> a & 1:
            return "indirect"
        return "unsupported"

    edges = [[a, b, relation(a, b)] for a, b, l in d["structureFlow"]["edges"]]
    direct = []
    for i, (a, b) in inputs.items():
        bits = b & peers[ms[i]["parent"]] & ~(1 << i)
        while bits:
            one = bits & -bits
            bits -= one
            direct.append([one.bit_length() - 1, i])
    mismatches = [
        r["path"] for j, r in enumerate(f["rows"]) if j >= len(rows) or r != rows[j]
    ]
    from collections import Counter

    print(
        name,
        seed,
        "ops",
        obs.ops,
        "calls",
        len(rows),
        "prefix mismatches",
        len(mismatches),
        "pred",
        Counter(e[-1] for e in edges),
        "direct",
        len(direct),
        "out",
        shapes(out)[:2],
        flush=True,
    )
    empty = [r["path"] for r in rows if r["inputs"] and 0 in r["inputs"][0]]
    result = dict(
        seed=seed,
        empty=empty,
        routes=obs.routes,
        filters=obs.filters,
        pool=big,
        modules=len(reg),
        runtimeOnly=[name for mod, name in external.values()],
        rows=len(rows),
        ops=obs.ops,
        output=shapes(out),
        mismatch=mismatches,
        calls=sorted(calls),
        edges=edges,
        direct=direct,
    )
    assert not mismatches
    return result


if __name__ == "__main__":
    import gzip

    baseline = "overlay12.json.gz"
    if "--holdout" in sys.argv:
        sys.argv.remove("--holdout")
        baseline = "holdout12.json.gz"
    with gzip.open(Path(__file__).parent / "baselines" / baseline) as file:
        cases = json.load(file)
    for name in sys.argv[1:] or cases:
        case = cases[name]
        results = [audit(name, seed) for seed in case["seeds"]]
        seen = set(tuple(e) for result in results for e in result["direct"])
        labels = {}
        for result in results:
            for a, b, kind in result["edges"]:
                labels.setdefault((a, b), set()).add(kind)
        for a, b, label in case["edges"]:
            assert label in labels[a, b], (name, a, b, labels[a, b])
        assert set(map(tuple, case["serial"])) <= seen
        if "missed" in case:
            assert seen - labels.keys() == set(map(tuple, case["missed"]))
