"""Independent CPU reference for static analysis tests. No code here is imported by NNDE."""

import ast
import hashlib
import json
import weakref
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from nnde.comparison import FUNCTIONS
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

CASES = json.loads((Path(__file__).parent / "baselines/paired.json").read_text())


def reviewed_model(row, sources):
    # Only class definitions from exact, previously reviewed test fixtures.
    # Never import a repository or execute module-level statements.
    ns = dict(torch=torch, nn=nn, F=F, np=np)
    for spec in row["sources"]:
        src = sources[spec["file"]]
        if hashlib.sha256(src.encode()).hexdigest() != spec["sha256"]:
            raise ValueError("Unreviewed source file")
        tree = ast.parse(src)
        # Only modules and autograd Functions. Skip unrelated helpers.
        tree.body = [
            c
            for c in tree.body
            if isinstance(c, ast.ClassDef)
            and len(c.bases) == 1
            and ast.unparse(c.bases[0]) in ("nn.Module", "torch.autograd.Function")
        ]
        exec(compile(tree, spec["file"], "exec"), ns)
    kwargs = {
        k: (
            SimpleNamespace(**v["namespace"])
            if isinstance(v, dict) and "namespace" in v
            else v
        )
        for k, v in row["kwargs"].items()
    }
    return ns[row["entry"]](**kwargs).eval()


def tensors(v):
    if isinstance(v, torch.Tensor):
        yield v
    elif isinstance(v, (tuple, list)):
        for x in v:
            yield from tensors(x)
    elif isinstance(v, dict):
        for x in v.values():
            yield from tensors(x)


class Projection:
    def __init__(self):
        self.count = Counter()
        self.edges = set()
        self.shapes = {}

    def mark(self, name, parents, shapes=None):
        self.count[name] += 1
        label = name + "#" + str(self.count[name])
        self.edges.update((p, label) for p in parents)
        self.shapes[label] = shapes
        return {label}


class Recorder(TorchFunctionMode):
    def __init__(self, functions):
        self.graph = Projection()
        self.functions = functions
        self.tags = {}
        self.stack = []

    def put(self, value, labels):
        for t in tensors(value):
            self.tags[id(t)] = (weakref.ref(t), labels)

    def get(self, value):
        out = set()
        for t in tensors(value):
            item = self.tags.get(id(t))
            if item and item[0]() is t:
                out.update(item[1])
        return out

    def mark(self, name, parents, value):
        self.put(
            value,
            self.graph.mark(name, parents, [list(t.shape) for t in tensors(value)]),
        )

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if self.stack and self.stack[-1][1]:
            return func(*args, **kwargs)
        parents = self.get((args, kwargs))
        y = func(*args, **kwargs)
        name = func.__name__
        if parents:
            if self.functions and name in FUNCTIONS and any(True for t in tensors(y)):
                scope = self.stack[-1][0] if self.stack else ""
                self.mark(scope + "@" + name, parents, y)
            else:
                self.put(y, parents)
        return y

    def capture(self, model, args):
        handles = []

        def enter(name, leaf):
            def hook(module, args, kwargs):
                self.stack.append((name, leaf, self.get((args, kwargs))))

            return hook

        def leave(module, args, y):
            name, leaf, parents = self.stack.pop()
            if leaf:
                self.mark(name, parents, y)

        for name, m in model.named_modules():
            handles.extend(
                [
                    m.register_forward_pre_hook(
                        enter(name, not bool(list(m.children()))), with_kwargs=True
                    ),
                    m.register_forward_hook(leave),
                ]
            )
        try:
            for i, x in enumerate(args):
                self.mark("$in" + str(i), set(), x)
            with torch.no_grad(), self:
                y = model(*args)
            for i, x in enumerate(tensors(y)):
                assert torch.isfinite(x).all()
                self.graph.mark("$out" + str(i), self.get(x), [list(x.shape)])
            return self.graph
        finally:
            for h in handles:
                h.remove()


def run(row, data, docs, seed):
    torch.manual_seed(seed)
    model = reviewed_model(row, {name: body for name, body in docs.values()})
    shapes = {name: list(t.shape) for name, t in model.state_dict().items()}
    ref = {name: v["shape"] for name, v in data["weights"].items()}
    if shapes != ref:
        diff = [
            (name, ref.get(name), shapes.get(name))
            for name in ref.keys() | shapes.keys()
            if ref.get(name) != shapes.get(name)
        ]
        raise ValueError((len(diff), diff[:3]))
    args = [torch.randn(*shape) for shape in row["inputs"]]
    out = {}
    for flag in (False, True):
        g = Recorder(flag).capture(model, [x.clone() for x in args])
        out["functions" if flag else "modules"] = dict(
            edges=sorted(g.edges), shapes=g.shapes
        )
    return out
