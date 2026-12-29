"""Bounded constant folding for integer shape expressions on Meta tensors.

Unknown is represented by no binding. A dimension alone cannot prove the
contents of a tensor. Expressions are derived solely from known operands.
"""

import weakref
from dataclasses import dataclass

import torch

INTS = {torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8, torch.bool}
FACTORIES = {"arange", "zeros", "ones", "full"}
PURE = set("""view _unsafe_view reshape expand unsqueeze squeeze transpose permute
slice select narrow clone detach alias contiguous _to_copy add sub rsub mul
floor_divide remainder fmod neg abs clamp clamp_min clamp_max minimum maximum
sum prod amin amax min max cumsum cumprod eq ne lt le ge gt logical_and
logical_or logical_not bitwise_and bitwise_or bitwise_not bitwise_xor
any all cat stack where gather index_select repeat flip""".split())


@dataclass
class Term:
    value: torch.Tensor
    expr: str
    depth: int = 0


class Bindings:
    def __init__(self):
        self.items = {}

    def put(self, t, value):
        if t.is_inference():
            return
        key = id(t)
        items = self.items

        def drop(ref):
            if items.get(key, (None,))[0] is ref:
                items.pop(key, None)

        self.items[key] = (weakref.ref(t, drop), t._version, value)

    def get(self, t):
        entry = self.items.get(id(t))
        if entry and entry[0]() is t and entry[1] == t._version:
            return entry[2]


class Unknown(Exception):
    pass


class Expressions:
    MAX_DEPTH = 48
    MAX_ELEMENTS = 262144

    def __init__(self):
        self.values = Bindings()
        self.remaining = 4 * 1024 * 1024

    def fold(self, func, args, kw, out):
        if (
            not torch.is_tensor(out)
            or not out.is_meta
            or out.dtype not in INTS
            or out.is_inference()
        ):
            return
        op = func._schema.name.split("::")[-1]
        if func._schema.is_mutable or op not in FACTORIES | PURE:
            return
        n = out.numel()
        if n > self.MAX_ELEMENTS or self.remaining < n:
            return
        # Replay only pure, bounded integer operations with proven operands.
        # No model callbacks, floating activations or random/empty factories.
        depth = 0
        parts = []

        def resolve(x):
            nonlocal depth
            if torch.is_tensor(x):
                if (
                    x.dtype not in INTS
                    or x.numel() > self.MAX_ELEMENTS
                    or isinstance(x, torch.nn.Parameter)
                ):
                    raise Unknown
                if x.is_meta:
                    term = self.values.get(x)
                    if term is None:
                        raise Unknown
                    depth = max(depth, term.depth + 1)
                    if depth > self.MAX_DEPTH:
                        raise Unknown
                    parts.append(term.expr)
                    return term.value
                if x.device.type != "cpu" or x.layout != torch.strided:
                    raise Unknown
                parts.append("control" + str(list(x.shape)))
                return x.clone()
            if isinstance(x, (tuple, list)):
                return type(x)(resolve(v) for v in x)
            if isinstance(x, (int, bool)):
                parts.append(str(x))
            elif isinstance(x, float):
                raise Unknown
            return x

        try:
            args2 = resolve(args)
            opts = {}
            for key, value in kw.items():
                opts[key] = resolve(value) if torch.is_tensor(value) else value
                if key not in (
                    "pin_memory",
                    "device",
                    "layout",
                    "dtype",
                    "memory_format",
                    "non_blocking",
                ) and not torch.is_tensor(value):
                    parts.append(key + "=" + str(value))
            if op in FACTORIES or op == "_to_copy":
                opts["device"] = torch.device("cpu")
            if op not in FACTORIES and not parts:
                return
            self.remaining -= max(n, 1)
            result = func(*args2, **opts)
            if (
                not torch.is_tensor(result)
                or result.shape != out.shape
                or result.dtype != out.dtype
                or result.device.type != "cpu"
            ):
                return
            text = op + "(" + ", ".join(parts) + ")"
            self.values.put(
                out, Term(result, text if len(text) <= 150 else op + "(…)", depth)
            )
        except (
            Unknown,
            RuntimeError,
            ValueError,
            OverflowError,
            IndexError,
            TypeError,
            NotImplementedError,
        ):
            return

    def evaluate(self, func, args, kw):
        ops = torch.ops.aten
        if func in (
            ops._local_scalar_dense.default,
            ops.nonzero.default,
            ops._to_copy.default,
        ):
            t = self.values.get(args[0])
            if t is None:
                return
            if func is ops._local_scalar_dense.default:
                value = t.value.item()
                return value, dict(kind="scalar", expression=t.expr, value=value)
            if func is ops.nonzero.default:
                if t.value.numel() * max(1, t.value.ndim) > self.MAX_ELEMENTS:
                    return
                indices = func(t.value)
                return indices, dict(
                    kind="mask",
                    expression=t.expr,
                    selected=indices.shape[0],
                    total=t.value.numel(),
                )
            if (
                kw.get("device") is not None
                and torch.device(kw["device"]).type == "cpu"
            ):
                return func(t.value, *args[1:], **kw), dict(
                    kind="transfer", expression=t.expr
                )
        if func in (ops.index.Tensor, ops.index_put_.default, ops.index_put.default):
            indices = list(args[1])
            terms = []
            for j, v in enumerate(indices):
                if v is not None and v.is_meta and v.dtype == torch.bool:
                    term = self.values.get(v)
                    if term is None:
                        return
                    indices[j] = term.value
                    terms.append(term)
            if terms:
                t = terms[0]
                return func(args[0], indices, *args[2:], **kw), dict(
                    kind="mask",
                    expression=t.expr,
                    selected=int(t.value.sum()),
                    total=t.value.numel(),
                )
