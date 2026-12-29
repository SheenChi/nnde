"""Bounded index controls for Meta execution. Never materialize router logits."""

import math
import weakref

import torch
from .symbolic import Expressions, Bindings


class IndexPlan:
    # Bound the *expanded* selection matrix as well as the index tensor.
    MAX_ELEMENTS = 1_048_576
    MAX_CHOICES = 512

    def __init__(self, scenario="strict", decisions=""):
        if scenario not in ("strict", "spread", "compact"):
            raise ValueError("Unknown index policy")
        if (
            not isinstance(decisions, str)
            or len(decisions) > 64
            or set(decisions) - set("01")
        ):
            raise ValueError("Expected up to 64 boolean choices (0 or 1)")
        self.scenario = scenario
        self.decisions = decisions
        self.used = 0
        self.choices = []
        self.expr = Expressions()
        self.evidence = None
        self.exclusions = Bindings()
        self.cumulative = Bindings()
        self.limits = Bindings()
        self.zero = Bindings()
        self.routes = Bindings()
        self.pending = None

    def dispatch(self, func, args, kw):
        self.pending = None
        ops = torch.ops.aten
        self.evidence = None
        exact = self.expr.evaluate(func, args, kw)
        if exact is not None:
            y, self.evidence = exact
            return y
        if (
            func in (ops.argmax.default, ops.max.dim, ops.topk.default)
            and args[0].is_meta
        ):
            term = self.expr.values.get(args[0])
            if term is not None:
                self.evidence = dict(kind="selection", expression=term.expr)
                return func(term.value, *args[1:], **kw)
            if self.scenario != "strict" and args[0].is_floating_point():
                return self.select(func, args, kw)
        if (
            func is ops._local_scalar_dense.default
            and args[0].is_meta
            and args[0].dtype == torch.bool
            and args[0].numel() == 1
            and self.used < len(self.decisions)
        ):
            decision = self.decisions[self.used] == "1"
            self.used += 1
            self.pending = dict(kind="predicate", value=decision)
            return decision
        if self.scenario != "strict":
            if func is ops.zeros.default:
                out = func(*args, **kw)
                if (
                    out.is_meta
                    and not out.is_inference()
                    and out.numel() <= self.MAX_ELEMENTS
                ):
                    self.zero.put(out, True)
                self.expr.fold(func, args, kw, out)
                return out
            if func is ops.scatter.value:
                base, _, index = args[:3]
                zero = self.zero.get(base)
                route = self.routes.get(index)
                if zero and route:
                    # Preserve the semantics of zeros.scatter(index, scalar).
                    # Do not infer contents of an arbitrary Meta destination.
                    return func(torch.zeros_like(base, device="cpu"), *args[1:], **kw)
        out = func(*args, **kw)
        self.expr.fold(func, args, kw, out)
        if self.scenario != "strict":
            self.track_mask(func, args, out)
        return out

    def select(self, func, args, kw):
        ops = torch.ops.aten
        x = args[0]
        top = func is ops.topk.default
        pair = func is ops.max.dim
        k = args[1] if top else 1
        pos = 2 if top else 1
        dim = args[pos] if len(args) > pos else (-1 if top else None)
        original = func(*args, **kw)
        if not x.ndim or not k:
            return original
        flat = dim is None
        dim = 0 if flat else dim % x.ndim
        width = x.numel() if flat else x.shape[dim]
        idx = original[1] if top or pair else original
        if (
            max(1, idx.numel()) * width > self.MAX_ELEMENTS
            or len(self.choices) >= self.MAX_CHOICES
        ):
            raise ValueError("Index scenario budget exceeded")
        rows = idx.numel() // k
        seq = torch.arange(k if self.scenario == "compact" else rows * k, device="cpu")
        positions = seq.reshape(-1, k).expand(rows, k).remainder(width)
        banned = self.exclusions.get(x)
        if banned is not None:
            mask = (
                banned.reshape(1, -1)
                if flat
                else banned.movedim(dim, -1).reshape(rows, width)
            )
            # Preserve prior -inf exclusions when repeatedly selecting maxima.
            if top and len(args) > 3 and not args[3]:
                raise ValueError("Cannot infer minima of masked scores")
            if (mask.sum(1) > width - k).any():
                raise ValueError("Insufficient unmasked indices")
            order = (torch.arange(width)[None, :] + positions[:, :1]) % width
            valid = ~mask.gather(1, order)
            positions = order[valid & (valid.cumsum(1) <= k)].reshape(rows, k)
        shape = () if flat else (*x.shape[:dim], *x.shape[dim + 1 :])
        concrete = positions.reshape(*shape, k)
        if not flat:
            concrete = concrete.movedim(-1, dim)
        concrete = concrete.reshape(idx.shape).contiguous()
        self.routes.put(concrete, True)
        kind = "topk" if top else ("max.dim" if pair else "argmax")
        self.pending = dict(
            kind=kind,
            axis=dim,
            width=width,
            k=k,
            rows=rows,
            counts=torch.bincount(concrete.flatten(), minlength=width).tolist(),
        )
        if flat:
            self.pending["flatten"] = True
        if banned is not None:
            self.pending["excluded"] = int(banned.sum())
        return (original[0], concrete) if top or pair else concrete

    def track_mask(self, func, args, out):
        ops = torch.ops.aten
        if (
            func is ops.scatter.value
            and out.is_meta
            and out.numel() <= self.MAX_ELEMENTS
            and args[3] == -math.inf
            and args[2].device.type == "cpu"
        ):
            prior = self.exclusions.get(args[0])
            if prior is None:
                prior = torch.zeros(out.shape, dtype=torch.bool, device="cpu")
            self.exclusions.put(out, prior.scatter(args[1], args[2], True))
        if (
            func is ops.masked_fill.Scalar
            and args[2] == -math.inf
            and out.is_meta
            and out.numel() <= self.MAX_ELEMENTS
        ):
            mask = args[1]
            if mask.is_meta:
                term = self.expr.values.get(mask)
                mask = term.value if term else None
            if (
                mask is not None
                and mask.dtype == torch.bool
                and mask.device.type == "cpu"
            ):
                prior = self.exclusions.get(args[0])
                self.exclusions.put(
                    out,
                    mask.expand(out.shape).clone() if prior is None else prior | mask,
                )
        # Record a capacity filter only for a binary input multiplied by
        # a threshold on its own cumulative count, with no intervening writes.
        if (
            not torch.is_tensor(out)
            or out.device.type != "cpu"
            or out.numel() > self.MAX_ELEMENTS
        ):
            return
        if (
            func is ops.cumsum.default
            and not args[0].is_floating_point()
            and not args[0].is_inference()
        ):
            self.cumulative.put(out, (weakref.ref(args[0]), args[0]._version, args[1]))
        if func in (ops.le.Scalar, ops.lt.Scalar) and type(args[1]) is int:
            start = self.cumulative.get(args[0])
            if start:
                self.limits.put(out, (*start, args[1] - int(func is ops.lt.Scalar)))
        if func is ops.mul.Tensor:
            for data, mask in (args[:2], args[1::-1]):
                lim = self.limits.get(mask)
                if (
                    lim
                    and lim[0]() is data
                    and data._version == lim[1]
                    and ((data == 0) | (data == 1)).all()
                ):
                    total = int(data.sum())
                    kept = int(out.sum())
                    self.evidence = dict(
                        kind="capacity",
                        axis=lim[2],
                        limit=lim[3],
                        selected=kept,
                        total=total,
                        dropped=total - kept,
                    )
                    break

    def commit(self, event):
        if self.pending is not None:
            self.choices.append(dict(event=event, **self.pending))
            self.pending = None
