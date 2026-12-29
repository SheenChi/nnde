"""Eager project capture. Trace actual object references, including bridge boundaries."""

from __future__ import annotations

import functools
import linecache
import math
import os
import runpy
import sys
import weakref
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode, _get_current_dispatch_mode
from torch.utils._pytree import tree_leaves

from .structure import Structure

HERE = os.path.dirname(__file__) + os.sep
TORCH = os.path.dirname(torch.__file__) + os.sep


def clean(x):
    if isinstance(x, (int, bool)):
        return x
    return float(x) if math.isfinite(x) else str(x)


def snapshot(t, side=8, skip=False):
    a = isinstance(t, np.ndarray)
    d = {
        "shape": list(t.shape),
        "dtype": str(t.dtype).removeprefix("torch."),
        "device": "numpy" if a else str(t.device),
    }
    if skip or not side:
        return d
    if a:
        if not t.size or t.dtype.kind not in "biufc":
            return d
        if np.iscomplexobj(t):
            d["abs"] = True
        v = np.abs(t) if np.iscomplexobj(t) else t
        m = v.reshape(-1, v.shape[-1] if v.ndim else 1)
        data = m[:side, :side].tolist()
        m = m.astype("float64", copy=False)
        f = m[np.isfinite(m)]
        stat = [f.min(), f.max(), f.mean()] if f.size else [None] * 3
        stat += [m.size - f.size, int(np.isnan(m).sum())]
        d["zeros"] = int((m == 0).sum())
    else:
        if (
            t.is_meta
            or t.is_quantized
            or t.layout != torch.strided
            or getattr(t, "is_nested", False)
            or not t.numel()
        ):
            return d
        v = t.detach()
        if v.is_complex():
            v = v.abs()
            d["abs"] = True
        m = v.reshape(-1, v.shape[-1] if v.ndim else 1)
        data = m[:side, :side].cpu().tolist()
        f = m if m.dtype == torch.float64 else m.float()
        ok = torch.isfinite(f)
        n = ok.sum()
        stat = torch.stack(
            [
                f.masked_fill(~ok, float("inf")).amin(),
                f.masked_fill(~ok, -float("inf")).amax(),
                f.masked_fill(~ok, 0).sum() / n.clamp_min(1),
                (~ok).sum(),
                torch.isnan(f).sum(),
                (f == 0).sum(),
            ]
        ).tolist()
        d["zeros"] = int(stat.pop())
        if not math.isfinite(stat[0]):
            stat[:3] = [None] * 3
    if stat[2] is not None and not math.isfinite(stat[2]):
        # Summing even finite values can overflow. Scale first.
        scale = max(abs(stat[0]), abs(stat[1]))
        stat[2] = (
            float((f / scale).mean() * scale)
            if a
            else float((f.masked_fill(~ok, 0) / scale).sum() / n.clamp_min(1) * scale)
        )
    if side:
        rows, cols = m.shape
        if rows * cols > side * side and (rows > side or cols > side):
            ri = np.linspace(0, rows - 1, min(10, side, rows), dtype=int)
            ci = np.linspace(0, cols - 1, min(10, side, cols), dtype=int)
            if a:
                preview = m[np.ix_(ri, ci)].tolist()
            else:
                rr = torch.tensor(ri, device=m.device)
                cc = torch.tensor(ci, device=m.device)
                preview = m[rr[:, None], cc[None, :]].cpu().tolist()
            d["sample"] = [
                [
                    (
                        clean(x)
                        if not isinstance(x, float) or not math.isfinite(x)
                        else float(f"{x:.5g}")
                    )
                    for x in row
                ]
                for row in preview
            ]
    d["values"] = [[clean(x) for x in row] for row in data]
    d["stat"] = [None if x is None else clean(float(x)) for x in stat]
    return d


def leaves(obj):
    return [t for t in tree_leaves(obj) if isinstance(t, (torch.Tensor, np.ndarray))]


def storage(t):
    if not isinstance(t, torch.Tensor) or t.layout != torch.strided:
        return None
    try:
        return t.untyped_storage()._cdata
    except RuntimeError:
        return None


class Trace(TorchDispatchMode):
    def __init__(self, name, root, side=8, limit=100000):
        super().__init__()
        self.root = os.path.abspath(root) + os.sep
        self.data = {
            "version": 2,
            "name": name,
            "sourceKind": "runtime",
            "engine": "PyTorch " + str(torch.__version__),
            "events": [],
            "calls": [],
            "warnings": [],
            "sample": side,
        }
        self.refs, self.written, self.params, self.names = {}, {}, {}, {}
        self.side, self.limit = side, limit
        self.prev, self.route = [], []
        self.busy = False
        self.api = False
        self.allow_partial = False
        self.failure_site = None
        self.entries = defaultdict(list)
        self.retain_failure = False
        self.pending = {}
        self.observe = None
        self.include_source = False
        self.data["names"] = {}
        self.data["lines"] = {}
        self.occ = defaultdict(int)

        self.structure = Structure(self.data)

    def register(self, m, frames=()):
        self.structure.register(m, self.names, self.params, frames)

    def source(self, file):
        if file.startswith(self.root):
            return file[len(self.root) :]
        if "/site-packages/" in file:
            return file.split("/site-packages/")[-1]
        return os.path.basename(file)

    def trace_stack(self, fr):
        frames = []
        seen_project = self.api
        while fr:
            code = fr.f_code
            file, fn = code.co_filename, code.co_name
            if file.startswith(HERE):
                if fn == "__torch_function__":
                    fr = fr.f_back
                    continue
                break
            if file.startswith("<frozen importlib") or fn in (
                "__init__",
                "reset_parameters",
                "load_state_dict",
                "_load_from_state_dict",
                "load_checkpoint",
                "load_from_checkpoint",
                "restore_from",
                "_apply",
                "_load",
                "_legacy_load",
            ):
                return None
            local = file.startswith(self.root) and "/site-packages/" not in file
            lib = file.startswith(TORCH)
            if local:
                seen_project = True
            if (
                local or fn == "forward" or ("site-packages/" in file and not lib)
            ) and not file.startswith("<"):
                owner = fr.f_locals.get("self")
                ismod = isinstance(owner, torch.nn.Module)
                if (local or ismod or fn == "forward") and fn not in (
                    "__call__",
                    "_call_impl",
                    "_wrapped_call_impl",
                    "<module>",
                    "<listcomp>",
                    "<dictcomp>",
                    "<genexpr>",
                    "decorate_context",
                    "_slow_forward",
                    "<lambda>",
                ):
                    frames.append((fr, owner if ismod else None))
                elif fn == "<module>" and local:
                    frames.append((fr, None))
            fr = fr.f_back
        if not seen_project:
            return None
        frames.reverse()
        return frames

    def enter_module(self, mod, args, kwargs):
        # Test dimensions before the forward can reshape or rebind inputs.
        # This is strictly shape metadata. Empty tensors are still calls.
        ts = leaves((args, kwargs))
        first = list(ts[0].shape) if ts else None
        self.entries[id(mod)].append(
            (first, bool(ts) and all(0 in t.shape for t in ts))
        )

    def returned_module(self, mod, args, out):
        # Hooks also see tensor identities and eval-time no-ops for which
        # dispatch emits no operator. An exceptional exit must not count.
        mid = self.structure.entry(mod, self.structure.ids)
        if mid is not None:
            self.data.setdefault("moduleReturns", []).append(mid)

    def leave_module(self, mod, args, out):
        stack = self.entries.get(id(mod))
        if stack:
            stack.pop()

    def route_for(self, frames):
        m = 0
        while m < min(len(frames), len(self.prev)) and self.prev[m] is frames[m][0]:
            m += 1
        self.prev = self.prev[:m]
        self.route = self.route[:m]
        calls = self.data["calls"]
        for fr, owner in frames[m:]:
            self.prev.append(fr)
            f = fr.f_code
            name = f.co_name
            typ = "function"
            label = ""
            if owner is not None:
                self.register(owner, frames)
                label = self.names[id(owner)][1]
                typ = "module"
                cls = type(owner).__name__
                name = cls if name == "forward" else name
            elif name == "<module>":
                name = os.path.basename(f.co_filename)
                typ = "script"
            parent = self.route[-1] if self.route else -1
            occ = (parent, name, label)
            self.occ[occ] += 1
            calls.append(
                {
                    "name": name,
                    "kind": typ,
                    "attr": label,
                    "parent": parent,
                    "run": self.occ[occ],
                    "file": self.source(f.co_filename),
                    "line": f.co_firstlineno,
                }
            )
            if owner is not None:
                calls[-1]["module"] = self.names[id(owner)][2]
                calls[-1]["method"] = f.co_name
                if f.co_name == "forward" and self.entries.get(id(owner)):
                    first, empty = self.entries[id(owner)][-1]
                    if first is not None:
                        calls[-1]["firstInputShape"] = first
                        if empty:
                            calls[-1]["emptyInput"] = True
            self.route.append(len(calls) - 1)
        if frames:
            fr = frames[-1][0]
            src = [self.source(fr.f_code.co_filename), fr.f_lineno]
            if self.include_source and fr.f_code.co_filename.startswith(self.root):
                key = f"{src[0]}:{src[1]}"
                if key not in self.data["lines"]:
                    self.data["lines"][key] = linecache.getline(
                        fr.f_code.co_filename, fr.f_lineno
                    ).strip()[:280]
        else:
            src = ["", 0]
        return self.route[-1] if self.route else -1, src

    @staticmethod
    def lookup(mapping, t):
        pair = mapping.get(id(t))
        if pair and pair[0]() is t:
            return pair[1]

    def get(self, t):
        direct = self.lookup(self.refs, t)
        if direct is not None:
            return direct
        if isinstance(t, np.ndarray):
            base = t.base
            while isinstance(base, np.ndarray):
                got = self.lookup(self.refs, base)
                if got is not None:
                    return got
                base = base.base

    def label(self, frames, values):
        wanted = {id(v): v for v in values}
        for fr, _ in reversed(frames[-5:]):
            for tag, v in fr.f_locals.items():
                if not tag or tag.startswith("_"):
                    continue
                pairs = [(tag, v)]
                if isinstance(v, dict) and len(v) < 32:
                    pairs.extend(
                        (k, x)
                        for k, x in v.items()
                        if type(k) == str and k.isidentifier()
                    )
                if hasattr(type(v), "__dataclass_fields__") and hasattr(v, "__dict__"):
                    pairs.extend((tag + "." + k, x) for k, x in vars(v).items())
                for name, x in pairs:
                    if id(x) not in wanted:
                        continue
                    key = self.get(x)
                    if key is None:
                        continue
                    names = self.data["names"]
                    if (
                        key not in names
                        or (
                            names[key]
                            in ("x", "input", "out", "y", "t", "tensor", "a", "output")
                            and name
                            not in (
                                "x",
                                "input",
                                "out",
                                "y",
                                "t",
                                "tensor",
                                "a",
                                "output",
                            )
                        )
                        or ("." in name and "." not in names[key])
                    ):
                        names[key] = name

    def store(self, t, k):
        self.refs[id(t)] = (weakref.ref(t), k)

    def emit(
        self,
        op,
        inputs,
        outputs,
        site,
        weights=None,
        skip=False,
        kind="op",
        mutable=False,
    ):
        events = self.data["events"]
        if len(events) >= self.limit:
            if "event limit reached" not in self.data["warnings"]:
                self.data["warnings"].append("event limit reached")
            return
        call, src = site
        i = len(events)
        e = {
            "op": op,
            "call": call,
            "src": src,
            "inputs": inputs,
            "outputs": [],
            "kind": kind,
        }
        if weights:
            e["weights"] = weights
        for j, t in enumerate(outputs):
            try:
                d = snapshot(
                    t, self.side, skip or self.lookup(self.params, t) is not None
                )
            except (RuntimeError, TypeError, ValueError, OverflowError):
                d = snapshot(t, 0)
                d["unavailable"] = True
            e["outputs"].append(d)
            k = f"{i}:{j}"
            if (
                self.observe is not None
                and not skip
                and self.lookup(self.params, t) is None
            ):
                self.observe(k, t)
            self.store(t, k)
            if mutable:
                s = storage(t)
                if s is not None:
                    self.written[s] = (weakref.ref(t.untyped_storage()), k)
        events.append(e)

    def collect(self, name, args, out, frames, mutable=False, kind="op", site=None):
        if frames is None or len(self.data["events"]) > self.limit:
            return
        if site is None:
            site = self.route_for(frames)
        ins, weights, storage_inputs = [], [], []
        for t in args:
            par = self.lookup(self.params, t)
            if par is not None or isinstance(t, torch.nn.Parameter):
                weights.append([par or "parameter", list(t.shape)])
                continue
            k = self.get(t)
            if (
                k is not None
                and isinstance(t, np.ndarray)
                and self.lookup(self.refs, t) is None
            ):
                self.emit("ndarray.view", [k], [t], site, kind="bridge")
                k = self.get(t)
            if k is None:
                self.emit(
                    "Array" if isinstance(t, np.ndarray) else "Tensor",
                    [],
                    [t],
                    site,
                    kind="input",
                )
                k = self.get(t)
            if k is not None:
                ins.append(k)
            if self.written:
                latest = self.written.get(storage(t))
                if (
                    latest
                    and latest[0]() is not None
                    and latest[1] != k
                    and latest[1] not in ins
                    and (
                        k is None or int(latest[1].split(":")[0]) > int(k.split(":")[0])
                    )
                ):
                    storage_inputs.append(len(ins))
                    ins.append(latest[1])
        self.label(frames, args)
        skip = name.startswith(("empty", "new_empty", "resize_")) or (
            weights and not ins
        )
        before = len(self.data["events"])
        self.emit(name, ins, out, site, weights, skip, kind, mutable)
        if len(self.data["events"]) > before:
            for frame, _ in reversed(frames):
                file = frame.f_code.co_filename
                if file.startswith(self.root) and "/site-packages/" not in file:
                    loc = [self.source(file), frame.f_lineno]
                    self.data["events"][-1]["projectSite"] = loc
                    if self.include_source:
                        key = f"{loc[0]}:{loc[1]}"
                        if key not in self.data["lines"]:
                            self.data["lines"][key] = linecache.getline(
                                file, loc[1]
                            ).strip()[:280]
                    break
        if storage_inputs and len(self.data["events"]) > before:
            self.data["events"][-1]["storageInputs"] = storage_inputs

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        policy = getattr(self, "index_plan", None) if not self.busy else None
        mutable = getattr(getattr(func, "_schema", None), "is_mutable", False)
        if mutable and not self.busy and self.side:
            # Snapshots of in-place operands must precede dispatch. Suppress
            # tracing of bookkeeping. Never capture parameters as activations.
            frames = self.trace_stack(sys._getframe(1))
            if frames is not None:
                for value in leaves((args, kw)):
                    if (
                        self.get(value) is None
                        and not isinstance(value, torch.nn.Parameter)
                        and not self.lookup(self.params, value)
                    ):
                        self.emit(
                            "Tensor", [], [value], self.route_for(frames), kind="input"
                        )
        try:
            y = policy.dispatch(func, args, kw) if policy else func(*args, **kw)
        except (RuntimeError, ValueError, TypeError, IndexError) as error:
            # Commit an attempted operation only if the same exception escapes
            # the outer call. A model can catch a backend error and retry.
            if self.allow_partial and not self.busy:
                reason = str(error)
                value = (
                    "torch.nonzero()" in reason
                    or "Tensor.item() cannot be called on meta tensors" in reason
                    or "Cannot copy out of meta tensor" in reason
                )
                if value or self.retain_failure:
                    frames = self.trace_stack(sys._getframe(1))
                    if frames is not None:
                        op = str(func).removeprefix("aten.").removesuffix(".default")
                        self.failure_site = (
                            error,
                            op,
                            leaves((args, kw)),
                            frames,
                            self.route_for(frames),
                            value,
                        )
            raise
        if self.busy:
            return y
        self.busy = True
        try:
            frames = self.trace_stack(sys._getframe(1))
            if frames is not None:
                start = len(self.data["events"])
                self.collect(
                    str(func).removeprefix("aten.").removesuffix(".default"),
                    leaves((args, kw)),
                    leaves(y),
                    frames,
                    getattr(getattr(func, "_schema", None), "is_mutable", False),
                )
                if policy and policy.evidence and len(self.data["events"]) > start:
                    self.data["events"][-1]["control"] = policy.evidence
                if (
                    policy
                    and policy.pending is not None
                    and len(self.data["events"]) > start
                ):
                    self.data["events"][-1]["assumption"] = len(policy.choices)
                    policy.commit(len(self.data["events"]) - 1)
            elif policy and policy.pending is not None:
                raise RuntimeError("Cannot attribute a synthetic choice to the graph")
        finally:
            self.busy = False
        return y

    def profile(self, fr, event, value):
        if self.busy or event not in ("call", "return"):
            return
        code = fr.f_code
        fn = code.co_filename
        if (
            not fn.startswith(self.root)
            or fn.startswith(HERE)
            or "/site-packages/" in fn
            or "/third_party/" in fn
            or code.co_name.startswith("<")
        ):
            return
        self.busy = True
        try:
            if event == "call":
                ins = [v for v in fr.f_locals.values() if isinstance(v, np.ndarray)]
                if ins:
                    self.pending[id(fr)] = ins
            else:
                ins = self.pending.pop(id(fr), [])
                if not ins:
                    return
                vals = value if isinstance(value, tuple) else (value,)
                outputs = [
                    v
                    for v in vals
                    if isinstance(v, np.ndarray) and self.lookup(self.refs, v) is None
                ]
                if outputs or (isinstance(value, (list, dict)) and bool(value)):
                    self.collect(
                        code.co_name, ins, outputs, self.trace_stack(fr), kind="array"
                    )
        finally:
            self.busy = False

    @contextmanager
    def installed(self, project=False):
        original = torch.compile

        @contextmanager
        def native_execution():
            # Exit through the mode API: popping the C stack alone leaves Python
            # mode flags set, which can force the compiler down an eager path.
            if _get_current_dispatch_mode() is not self:
                yield
                return
            profile = sys.getprofile()
            sys.setprofile(None)
            self.__exit__(None, None, None)
            try:
                yield
            finally:
                self.__enter__()
                sys.setprofile(profile)

        @functools.wraps(original)
        def compile_wrapper(model=None, **opts):
            if model is None:
                return lambda f: compile_wrapper(f, **opts)
            with native_execution():
                compiled = original(model, **opts)
            module = isinstance(compiled, torch.nn.Module)
            if module and (compiled is model or "forward" not in vars(compiled)):
                return compiled
            invoke = compiled.forward if module else compiled

            @functools.wraps(invoke)
            def boundary(*args, **kw):
                if _get_current_dispatch_mode() is not self:
                    return invoke(*args, **kw)
                with native_execution():
                    out = invoke(*args, **kw)
                    ins = leaves((args, kw))
                    for obj in kw.values():
                        if not isinstance(obj, torch.Tensor) and hasattr(
                            obj, "__dict__"
                        ):
                            ins.extend(
                                v for v in vars(obj).values() if torch.is_tensor(v)
                            )
                    self.collect(
                        getattr(model, "__name__", type(model).__name__),
                        ins,
                        leaves(out),
                        self.trace_stack(sys._getframe(1)),
                        kind="compiled",
                    )
                return out

            if module:
                # OptimizedModule delegates setattr to the original module. Only
                # wrap the optimized instance's own forward during this trace.
                stack.callback(object.__setattr__, compiled, "forward", invoke)
                object.__setattr__(compiled, "forward", boundary)
                return compiled
            return boundary

        old_numpy = torch.Tensor.numpy

        @functools.wraps(old_numpy)
        def numpy_bridge(t, *args, **kw):
            if self.busy:
                return old_numpy(t, *args, **kw)
            self.busy = True
            try:
                a = old_numpy(t, *args, **kw)
                if self.get(t) is not None:
                    self.collect(
                        "Tensor.numpy",
                        [t],
                        [a],
                        self.trace_stack(sys._getframe(1)),
                        kind="bridge",
                    )
                return a
            finally:
                self.busy = False

        old_from = torch.from_numpy

        @functools.wraps(old_from)
        def array_bridge(a):
            t = old_from(a)
            if not self.busy:
                self.busy = True
                try:
                    self.collect(
                        "from_numpy",
                        [a],
                        [t],
                        self.trace_stack(sys._getframe(1)),
                        kind="bridge",
                    )
                finally:
                    self.busy = False
            return t

        with ExitStack() as stack:
            if project:
                stack.enter_context(patch.object(torch, "compile", compile_wrapper))
                stack.enter_context(patch.object(torch.Tensor, "numpy", numpy_bridge))
                stack.enter_context(patch.object(torch, "from_numpy", array_bridge))
                stack.callback(sys.setprofile, sys.getprofile())
                sys.setprofile(self.profile)
            stack.enter_context(self)
            try:
                yield self
            finally:
                self.prev.clear()
                self.pending.clear()


def _finish_fault(rec, error):
    """Only tag a failed op if the exact dispatch exception escaped."""
    site = rec.failure_site
    rec.failure_site = None
    before = len(rec.data["events"])
    if site and error is site[0] and before < rec.limit:
        _, op, args_seen, frames, route, needs_value = site
        rec.collect(op, args_seen, [], frames, site=route)
        if (
            len(rec.data["events"]) > before
            and not rec.data["events"][-1]["outputs"]
            and rec.data["events"][-1]["op"] == op
        ):
            rec.data["blocked"] = dict(
                op=op,
                event=len(rec.data["events"]) - 1,
                reason="value" if needs_value else "operator",
                error=diagnostic(error),
            )
    if "blocked" not in rec.data:
        rec.data["failure"] = diagnostic(error)
    rec.data["results"] = []


def capture_script(
    path,
    args=(),
    *,
    side=8,
    limit=100000,
    source=False,
    root=None,
    module=False,
    retain_failure=False,
):
    """Run an ordinary script or a python -m target without editing the project."""
    if module:
        target = str(path)
        if not all(part.isidentifier() for part in target.split(".")):
            raise ValueError("Expected a dotted Python module name")
        root = Path(root or os.getcwd()).resolve()
    else:
        path = Path(path).resolve()
        root = Path(root).resolve() if root else path.parent
        if not path.is_relative_to(root):
            raise ValueError("The entry point must be under --root")
        target = str(path)
    rec = Trace(target if module else path.name, root, side, limit)
    rec.include_source = source
    rec.allow_partial = rec.retain_failure = retain_failure
    old_argv, old_path = sys.argv, sys.path[:]
    sys.path.insert(0, str(root))
    if not module:
        sys.path.insert(0, str(path.parent))
    sys.argv = [target, *args]
    try:
        try:
            with rec.installed(project=True):
                if module:
                    runpy.run_module(target, run_name="__main__", alter_sys=True)
                else:
                    runpy.run_path(target, run_name="__main__")
        except SystemExit as stop:
            if stop.code not in (0, None):
                raise
        except Exception as error:
            if not retain_failure:
                raise
            _finish_fault(rec, error)
            if not rec.data["events"]:
                raise
    finally:
        rec.failure_site = None
        sys.argv = old_argv
        sys.path[:] = old_path
    if "event limit reached" in rec.data["warnings"] and not rec.data.get("blocked"):
        rec.data.setdefault(
            "failure", "Capture stopped at the event limit. Execution continued."
        )
        rec.data["results"] = []
    return rec.data


def _structure(model, d, supplied=None):
    # Independent metadata only. Source availability must never determine
    # whether an otherwise valid execution can be inspected.
    from .static_flow import structural_flow

    try:
        d["structureFlow"] = structural_flow(model, d["modules"], supplied)
    except (AttributeError, ValueError, TypeError, KeyError, RecursionError, OSError):
        d["warnings"].append("无法读取静态调用关系，保留原始模块层级。")


def diagnostic(error):
    return f"{type(error).__name__}: {str(error)[:500]}"


def registered_structure(model, error):
    rec = Trace(type(model).__name__, os.getcwd(), 0)
    rec.register(model)
    _structure(model, rec.data)
    rec.data.update(registrationOnly=True, failure=diagnostic(error), results=[])
    return rec.data


def capture(
    model,
    args=(),
    kwargs=None,
    *,
    side=8,
    limit=100000,
    root=None,
    allow_partial=False,
    retain_failure=False,
    index_plan=None,
    observe=None,
):
    rec = Trace(
        getattr(model, "__name__", type(model).__name__),
        root or os.getcwd(),
        side,
        limit,
    )
    rec.api = True
    rec.observe = observe
    rec.index_plan = index_plan
    if isinstance(model, torch.nn.Module):
        rec.register(model)
        _structure(model, rec.data, (len(args), set(kwargs or {})))
    # Give each distinct tensor argument a producer outside the model. An
    # input consumed only in a late branch must be visible at the graph root.
    for value in leaves((args, kwargs or {})):
        if isinstance(value, torch.nn.Parameter) or rec.lookup(rec.params, value):
            continue
        if rec.lookup(rec.refs, value) is not None:
            continue
        kind = "Array" if isinstance(value, np.ndarray) else "Tensor"
        rec.emit(kind, [], [value], (-1, ["", 0]), kind="input")
    rec.allow_partial = allow_partial
    rec.retain_failure = retain_failure
    try:
        with ExitStack() as hooks:
            if isinstance(model, torch.nn.Module):
                for m in model.modules():
                    hooks.enter_context(
                        m.register_forward_pre_hook(rec.enter_module, with_kwargs=True)
                    )
                    hooks.enter_context(m.register_forward_hook(rec.returned_module))
                    hooks.enter_context(
                        m.register_forward_hook(rec.leave_module, always_call=True)
                    )
            with rec.installed():
                result = model(*args, **(kwargs or {}))
    except (
        RuntimeError,
        ValueError,
        TypeError,
        IndexError,
        AssertionError,
        AttributeError,
        KeyError,
    ) as error:
        site = rec.failure_site
        if site and error is site[0]:
            _, op, args_seen, frames, route, needs_value = site
            if len(rec.data["events"]) >= limit:
                raise ValueError("event limit reached") from error
            rec.collect(op, args_seen, [], frames, site=route)
            rec.data["blocked"] = dict(
                op=op,
                event=len(rec.data["events"]) - 1,
                reason="value" if needs_value else "operator",
                error=diagnostic(error),
            )
        elif retain_failure and allow_partial:
            # Python exceptions may not correspond to any dispatched op.
            # Do not relabel the last successful operation as the failure.
            rec.data["failure"] = diagnostic(error)
        else:
            raise
        rec.data["results"] = []
        return None, rec.data
    finally:
        rec.failure_site = None
    rec.data.pop("blocked", None)
    rec.data["results"] = [rec.get(t) for t in leaves(result)]
    return result, rec.data
