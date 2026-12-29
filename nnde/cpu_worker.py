"""Standalone optional PyTorch worker. Refuse source processing without OS isolation."""

import __future__
import ast, builtins, ctypes, sys, sysconfig, os, resource, json
import math, typing, inspect, weakref, collections, functools, itertools, operator
import contextlib, io, types, dataclasses, re, copy
from collections import Counter
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(__file__))
from comparison import FUNCTIONS

sys.path.pop(0)


def isolate():
    resource.setrlimit(resource.RLIMIT_CPU, (24, 25))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    if sys.platform == "darwin":
        lib = ctypes.CDLL("/usr/lib/libsandbox.dylib")
        err = ctypes.c_char_p()
        if lib.sandbox_init(
            b"(version 1)(deny default)(allow sysctl-read)", 0, ctypes.byref(err)
        ):
            raise RuntimeError("sandbox")
        return "macOS sandbox"
    if sys.platform != "linux":
        raise RuntimeError("unsupported")
    # Single-threaded CPU, allow only memory, signals, clocks and the
    # already-open pipes. Fail closed if libseccomp is unavailable.
    resource.setrlimit(resource.RLIMIT_AS, (3 * 1024**3, 3 * 1024**3))
    api = ctypes.CDLL("libseccomp.so.2")
    api.seccomp_init.restype = ctypes.c_void_p
    api.seccomp_rule_add.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint,
    ]
    api.seccomp_load.argtypes = [ctypes.c_void_p]
    ctx = api.seccomp_init(0x50001)
    if not ctx:
        raise RuntimeError("seccomp")
    for (
        name
    ) in "read write close fstat lseek brk mmap mprotect munmap madvise mremap rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack exit exit_group futex getpid gettid getuid getrandom clock_gettime clock_nanosleep gettimeofday sched_yield sched_getaffinity getrusage times".split():
        nr = api.seccomp_syscall_resolve_name(name.encode())
        if nr >= 0 and api.seccomp_rule_add(ctx, 0x7FFF0000, nr, 0):
            raise RuntimeError("seccomp")
    if api.seccomp_load(ctx):
        raise RuntimeError("seccomp")
    return "Linux seccomp"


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


class Recording:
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

    def capture(self, model, args, kwargs, prefix):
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
            if prefix:
                name = prefix + ("." + name if name else "")
            handles.extend(
                [
                    m.register_forward_pre_hook(
                        enter(name, not bool(list(m.children()))), with_kwargs=True
                    ),
                    m.register_forward_hook(leave),
                ]
            )
        try:
            for i, x in enumerate([*args, *kwargs.values()]):
                self.mark("$in" + str(i), set(), x)
            with torch.no_grad(), self:
                y = model(*args, **kwargs)
            for i, x in enumerate(tensors(y)):
                if not torch.isfinite(x).all():
                    raise AssertionError("non-finite")
                self.graph.mark("$out" + str(i), self.get(x), [list(x.shape)])
            return self.graph
        finally:
            for h in handles:
                h.remove()


class Unsupported(Exception):
    pass


def reachable_methods(node):
    """Keep the exact implementations that can run during construction or inference."""
    if not isinstance(node, ast.ClassDef):
        return node
    methods = {v.name: v for v in node.body if isinstance(v, ast.FunctionDef)}
    if "forward" not in methods:
        return node
    keep = {
        n
        for n, m in methods.items()
        if n.startswith("__")
        or n
        in (
            "forward",
            "backward",
            "setup_context",
            "train",
            "eval",
            "state_dict",
            "named_modules",
            "extra_repr",
        )
        or any(isinstance(d, ast.Name) and d.id == "property" for d in m.decorator_list)
    }
    # Include initializer hooks, stored callbacks, and all methods reachable
    # by direct attribute access. Dynamic lookup is not a supported contract.
    todo = list(keep)
    while todo:
        for n in ast.walk(methods[todo.pop()]):
            if (
                isinstance(n, ast.Attribute)
                and n.attr in methods
                and n.attr not in keep
            ):
                keep.add(n.attr)
                todo.append(n.attr)
    out = copy.copy(node)
    out.body = [
        m for m in node.body if not isinstance(m, ast.FunctionDef) or m.name in keep
    ]
    return out


optional = {}


def materialize(data):
    """Select the transitive closure of definitions, no repository import or script."""
    roots = dict(
        torch=torch,
        numpy=np,
        typing=typing,
        math=math,
        collections=collections,
        functools=functools,
        itertools=itertools,
        operator=operator,
        dataclasses=dataclasses,
        **optional,
    )
    safe = {
        k: getattr(builtins, k)
        for k in "object super len min max abs pow range dict list set tuple int float bool str enumerate reversed zip sum any all round isinstance type slice map filter sorted next iter repr hasattr ValueError RuntimeError TypeError AssertionError NotImplementedError __build_class__ staticmethod classmethod property".split()
    }
    safe.pop("type")
    trees = {}
    resolved = {}

    def tree(file):
        if file not in trees:
            trees[file] = ast.parse(data["files"][file])
        return trees[file]

    def local_file(name, file, level):
        base = file.split("/")[:-level] if level else []
        suffix = "/".join([*base, *name.split(".")]) + ".py"
        hits = [
            k
            for k in data["files"]
            if k == suffix or not level and k.endswith("/" + suffix)
        ]
        if len(hits) != 1:
            raise Unsupported("dependency " + name)
        return hits[0]

    def resolve(file, name):
        key = (file, name)
        if key in resolved:
            return resolved[key]
        if len(resolved) > 200:
            raise Unsupported("definition budget")
        resolved[key] = None
        for node in tree(file).body:
            value = None
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for a in node.names:
                    local = a.asname or (
                        a.name
                        if isinstance(node, ast.ImportFrom)
                        else a.name.split(".")[0]
                    )
                    if name != local:
                        continue
                    module = node.module if isinstance(node, ast.ImportFrom) else a.name
                    if not module:
                        raise Unsupported("relative import")
                    root = module.split(".")[0]
                    if root not in roots or getattr(node, "level", 0):
                        if isinstance(node, ast.ImportFrom):
                            value = resolve(
                                local_file(module, file, node.level), a.name
                            )
                            if value is None:
                                raise Unsupported("missing " + name)
                            break
                        raise Unsupported("dependency " + root)
                    value = roots[root]
                    path = (
                        module.split(".")[1:]
                        if isinstance(node, ast.ImportFrom) or a.asname
                        else []
                    )
                    if isinstance(node, ast.ImportFrom):
                        path.append(a.name)
                    for part in path:
                        if part.startswith("__"):
                            raise Unsupported("private import")
                        value = getattr(value, part)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                if any(isinstance(t, ast.Name) and t.id == name for t in targets):
                    try:
                        value = ast.literal_eval(node.value)
                    except (ValueError, TypeError):
                        continue
            elif (
                isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == name
            ):
                node = reachable_methods(node)
                # The OS sandbox is mandatory even for these selected definitions.
                for t in ast.walk(node):
                    if isinstance(
                        t, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)
                    ):
                        raise Unsupported("dynamic statement")
                    if isinstance(t, ast.Attribute) and (
                        t.attr.startswith("__")
                        and t.attr != "__init__"
                        or t.attr
                        in (
                            "save",
                            "load",
                            "load_state_dict_from_url",
                            "from_pretrained",
                            "system",
                            "popen",
                            "exec",
                            "eval",
                            "write",
                            "read",
                            "open",
                            "spawn",
                            "fork",
                            "set_num_threads",
                            "set_num_interop_threads",
                            "set_default_device",
                            "load_library",
                            "ctypes",
                            "storage",
                            "data_ptr",
                        )
                    ):
                        raise Unsupported("restricted attribute")
                    if isinstance(t, ast.Name) and t.id in (
                        "eval",
                        "exec",
                        "open",
                        "compile",
                        "globals",
                        "locals",
                        "__import__",
                        "__builtins__",
                        "breakpoint",
                        "input",
                        "exit",
                    ):
                        raise Unsupported("restricted builtin")
                module_name = "isolated_model_" + str(len(resolved))
                module = sys.modules[module_name] = types.ModuleType(module_name)
                ns = module.__dict__
                ns["__builtins__"] = safe
                needed = {
                    x.id
                    for x in ast.walk(node)
                    if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load)
                }
                # Ignore unrelated packages shadowed by local arguments, but
                # never replace an absent import with a different implementation.
                for dep in sorted(needed - {name} - set(safe)):
                    v = resolve(file, dep)
                    if v is not None:
                        ns[dep] = v
                exec(
                    compile(
                        ast.Module([node], type_ignores=[]),
                        file,
                        "exec",
                        flags=__future__.annotations.compiler_flag,
                        dont_inherit=True,
                    ),
                    ns,
                )
                value = ns[name]
            if value is not None:
                resolved[key] = value
                return value
        return None

    entry = resolve(data["source"], data["entry"])
    if not isinstance(entry, type) or not issubclass(entry, nn.Module):
        raise Unsupported("not a torch module")
    return entry, tree(data["source"])


def example_kwargs(tree, entry):
    vals = {}
    rows = []

    def literal(n):
        if isinstance(n, ast.Name):
            return vals[n.id]
        return ast.literal_eval(n)

    for stmt in tree.body:
        for x in (
            stmt.body
            if isinstance(stmt, ast.If) and "__name__" in ast.unparse(stmt.test)
            else [stmt]
        ):
            if not isinstance(x, (ast.Assign, ast.Expr, ast.AnnAssign)):
                continue
            if isinstance(x, ast.Assign) and isinstance(x.targets[0], ast.Name):
                try:
                    vals[x.targets[0].id] = literal(x.value)
                except (ValueError, KeyError):
                    pass
            call = x.value
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == entry.__name__
            ):
                try:
                    rows.append(
                        dict(
                            inspect.signature(entry)
                            .bind_partial(
                                *[literal(y) for y in call.args],
                                **{k.arg: literal(k.value) for k in call.keywords},
                            )
                            .arguments
                        )
                    )
                except (ValueError, KeyError, TypeError):
                    pass
    return rows


def shape_hints(tree, entry, weights):
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == entry.__name__
    )
    init = next((n for n in cls.body if getattr(n, "name", "") == "__init__"), None)
    if not init:
        return {}
    found = collections.defaultdict(set)

    def examine(path, expr):
        if not isinstance(expr, ast.Call):
            return
        kind = ast.unparse(expr.func).split(".")[-1]
        if kind == "Sequential":
            for i, arg in enumerate(expr.args):
                examine(path + "." + str(i), arg)
        shape = weights.get(path + ".weight")
        if not shape:
            return
        if kind == "Linear":
            fields = ["in_features", "out_features"]
            dims = [1, 0]
        elif kind == "Embedding":
            fields = ["num_embeddings", "embedding_dim"]
            dims = [0, 1]
        elif kind in (
            "Conv1d",
            "Conv2d",
            "Conv3d",
            "ConvTranspose1d",
            "ConvTranspose2d",
            "ConvTranspose3d",
        ):
            if (
                any(
                    k.arg == "groups"
                    and not (isinstance(k.value, ast.Constant) and k.value.value == 1)
                    for k in expr.keywords
                )
                or len(expr.args) > 6
            ):
                return
            fields = ["in_channels", "out_channels"]
            dims = [0, 1] if "Transpose" in kind else [1, 0]
        elif kind.startswith("BatchNorm"):
            fields = ["num_features"]
            dims = [0]
        else:
            return
        for i, (name, idx) in enumerate(zip(fields, dims)):
            arg = (
                expr.args[i]
                if len(expr.args) > i
                else next((k.value for k in expr.keywords if k.arg == name), None)
            )
            if isinstance(arg, ast.Name) and idx < len(shape):
                found[arg.id].add(shape[idx])

    for n in init.body:
        if isinstance(n, ast.Assign):
            t = n.targets[0]
            if (
                isinstance(t, ast.Attribute)
                and isinstance(t.value, ast.Name)
                and t.value.id == "self"
            ):
                examine(t.attr, n.value)
    return {
        k: next(iter(v))
        for k, v in found.items()
        if k in inspect.signature(entry).parameters and len(v) == 1
    }


def candidates(entry, tree, data):
    cfg = data["config"]
    params = inspect.signature(entry).parameters
    blocks = [v for v in cfg.values() if isinstance(v, dict)]
    merged = {k: v for b in blocks + [cfg] for k, v in b.items() if k in params}
    for key in params:
        options = [v for k, v in cfg.items() if k.endswith("_" + key)]
        if key not in merged and len(options) == 1:
            merged[key] = options[0]
    hints = shape_hints(tree, entry, data["weights"])
    examples = example_kwargs(tree, entry)
    seen = set()
    for base in [merged, *examples, {}]:
        for kw in ({**merged, **base, **hints}, base):
            extra = {}
            for key, p in params.items():
                if (
                    key not in kw
                    and p.default is p.empty
                    and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
                ):
                    reads = {
                        a.attr
                        for a in ast.walk(tree)
                        if isinstance(a, ast.Attribute)
                        and isinstance(a.value, ast.Name)
                        and a.value.id == key
                    }
                    target = max([cfg, *blocks], key=lambda x: len(set(x) & reads))
                    if reads and not any(k.startswith("_") for k in target):
                        extra[key] = SimpleNamespace(**target)
                    elif key in ("cfg", "config", "args", "options", "params"):
                        extra[key] = cfg
            kw = {**kw, **extra}
            try:
                inspect.signature(entry).bind(**kw)
            except TypeError:
                continue
            sig = repr(kw)
            if sig in seen:
                continue
            seen.add(sig)
            yield kw
            if len(seen) >= 10:
                return


def input_plans(model, tree, cfg):
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == type(model).__name__
    )
    fwd = next(n for n in cls.body if getattr(n, "name", "") == "forward")
    params = [
        p
        for p in inspect.signature(model.forward).parameters.values()
        if p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    ]
    if not 1 <= len(params) <= 8:
        raise Unsupported("forward signature")
    modules = dict(model.named_modules())
    unpack = []
    if len(params) == 1 and params[0].kind != params[0].KEYWORD_ONLY:
        for stmt in fwd.body:
            if (
                isinstance(stmt, ast.Assign)
                and isinstance(stmt.value, ast.Name)
                and stmt.value.id == params[0].name
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], (ast.Tuple, ast.List))
            ):
                keys = stmt.targets[0].elts
                if 1 < len(keys) <= 8 and all(isinstance(k, ast.Name) for k in keys):
                    unpack = [params[0].replace(name=k.id) for k in keys]
                break

    def first_layer(name):
        for k, m in modules.items():
            if (not name or k == name or k.startswith(name + ".")) and isinstance(
                m,
                (
                    nn.Linear,
                    nn.Embedding,
                    nn.modules.conv._ConvNd,
                    nn.modules.rnn.RNNBase,
                    nn.modules.batchnorm._BatchNorm,
                ),
            ):
                return m

    def consumer(key):
        matches = []
        for node in ast.walk(fwd):
            if not isinstance(node, ast.Call):
                continue
            path = ast.unparse(node.func)
            if not path.startswith("self."):
                continue
            names = [
                x for x in ast.walk(node) if isinstance(x, ast.Name) and x.id == key
            ]
            if not names:
                continue
            m = first_layer(re.sub(r"\[(\d+)\]", r".\1", path[5:]))
            if m is not None:
                matches.append((node.lineno, -node.col_offset, m))
        return (
            min(matches, key=lambda a: a[:2])[2]
            if matches
            else (None if unpack else first_layer(""))
        )

    cfg = {**(cfg.get("input") if isinstance(cfg.get("input"), dict) else {}), **cfg}

    def positive(*names):
        return next(
            (cfg[k] for k in names if type(cfg.get(k)) is int and 0 < cfg[k] <= 65536),
            None,
        )

    def shape(p, side):
        m = consumer(p.name)
        if m is None:
            if unpack:
                return [1], "long"
            raise Unsupported("no input constraints")
        if isinstance(m, nn.Embedding):
            return ([1] if unpack else [1, 16]), "long"
        if p.name.endswith("_mask") or p.name == "mask":
            return [1, 16], "bool"
        if isinstance(m, nn.Linear):
            return [1, m.in_features], "float"
        if isinstance(m, nn.modules.rnn.RNNBase):
            return (
                [1, 16, m.input_size] if m.batch_first else [16, 1, m.input_size]
            ), "float"
        dims = int(type(m).__name__[-2])
        channels = m.num_features if hasattr(m, "num_features") else m.in_channels
        if side is None:
            s = cfg.get("input_shape", cfg.get("image_shape"))
            if (
                isinstance(s, list)
                and len(s) in (dims + 1, dims + 2)
                and all(type(k) is int and k > 0 for k in s)
                and s[-dims - 1] == channels
            ):
                return [1, *s[-dims - 1 :]], "float"
            if dims == 1:
                side = (
                    positive("seq_len", "samples", "input_length", "num_samples")
                    or 1024
                )
            else:
                side = positive("image_size", "img_size", "resolution") or (
                    32 if dims == 2 else 8
                )
        if dims == 3:
            side = min(side, 32)
        return [1, channels, *([side] * dims)], "float"

    seen = set()
    for side in [None, 32, 28, 64, 16, 128, 224, 256, 512, 1024]:
        plan = [shape(p, side) for p in (unpack or params)]
        if str(plan) in seen or sum(math.prod(s) for s, _ in plan) > 1_500_000:
            continue
        seen.add(str(plan))
        yield list(zip(unpack or params, plan)), bool(unpack)
        if unpack:
            continue
        # A model may expand single-channel data or concatenate features
        # before entering the first convolution.
        if len(params) == 1 and len(plan[0][0]) == 4 and side in (32, 64):
            for c in (1, 3):
                if c != plan[0][0][1]:
                    yield [(params[0], ([1, c, side, side], "float"))], False


def run(data, info):
    info["status"] = "dependency"
    entry, tree = materialize(data)
    info["status"] = "constructor"
    torch.manual_seed(37)
    best = None
    target = data["weights"]
    for i, kw in enumerate(candidates(entry, tree, data)):
        torch.manual_seed(37)
        info["constructors"] = i + 1
        try:
            model = entry(**kw).eval()
            got = {n: list(t.shape) for n, t in model.state_dict().items()}
            delta = sum(got.get(n) != target.get(n) for n in got.keys() | target.keys())
            if delta:
                best = delta if best is None else min(delta, best)
                del model
                continue
            break
        except Exception as e:
            info["reason"] = type(e).__name__
    else:
        if best is not None:
            info.update(status="mismatch", mismatches=best)
        return
    info.pop("reason", None)
    info.update(matched=len(got), arguments=sorted(kw), status="inputs")
    for i, (plan, packed) in enumerate(input_plans(model, tree, data["config"])):
        info.update(
            inputAttempts=i + 1,
            packed=packed,
            inputs=[s for _, (s, t) in plan],
            dtypes=[t for _, (s, t) in plan],
            names=[p.name for p, _ in plan],
        )
        args = []
        kwargs = {}
        torch.manual_seed(37)
        for p, (s, t) in plan:
            value = (
                torch.zeros(*s, dtype=torch.long)
                if t == "long"
                else (
                    torch.ones(*s, dtype=torch.bool) if t == "bool" else torch.randn(*s)
                )
            )
            if p.kind == p.KEYWORD_ONLY:
                kwargs[p.name] = value
            else:
                args.append(value)
        try:
            # Both projections use the same input and initialization.
            refs = {}
            for flag in (False, True):
                if i or flag:
                    torch.manual_seed(37)
                    model = entry(**kw).eval()
                torch.manual_seed(37)
                g = Recorder(flag).capture(
                    model,
                    (
                        [tuple(x.clone() for x in args)]
                        if packed
                        else [x.clone() for x in args]
                    ),
                    {k: x.clone() for k, x in kwargs.items()},
                    data["prefix"],
                )
                if not any(b.startswith("$out") for a, b in g.edges):
                    raise Unsupported("no tensor output")
                refs["functions" if flag else "modules"] = dict(
                    edges=sorted(g.edges), shapes=g.shapes
                )
            info.pop("reason", None)
            info.update(status="ok", reference=refs)
            return
        except (RuntimeError, ValueError, TypeError, IndexError, AssertionError) as e:
            info["reason"] = type(e).__name__
            if isinstance(e, (TypeError, AssertionError)):
                break


def main():
    global torch, nn, F, np, Recorder
    info = {"status": "dependency", "python": sys.version.split()[0]}
    try:
        paths = sysconfig.get_paths()
        # -S skips .pth and sitecustomize. Before Python 3.14 it also
        # skips virtualenv prefix selection, so recover that path explicitly.
        base = os.path.dirname(os.path.dirname(sys.executable))
        if os.path.isfile(os.path.join(base, "pyvenv.cfg")):
            vpath = os.path.join(
                base, "lib", "python%d.%d" % sys.version_info[:2], "site-packages"
            )
            sys.path.append(vpath)
        else:
            sys.path.extend([paths["purelib"], paths["platlib"]])
        try:
            from packaging.requirements import Requirement
        except ImportError:
            Requirement = None
        import torch, numpy as np
        from torch import nn
        from torch.nn import functional as F

        # Only known local runtime components can load before isolation.
        if "hub" in sys.argv[1:]:
            try:
                from huggingface_hub import PyTorchModelHubMixin

                optional["huggingface_hub"] = SimpleNamespace(
                    PyTorchModelHubMixin=PyTorchModelHubMixin
                )
            except ImportError:
                pass
        if "vision" in sys.argv[1:]:
            try:
                import torchvision

                optional["torchvision"] = torchvision
            except (ImportError, RuntimeError):
                pass
        if "rearrange" in sys.argv[1:]:
            try:
                import einops

                optional["einops"] = einops
            except ImportError:
                pass

        class Recorder(Recording, torch.overrides.TorchFunctionMode):
            pass

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.manual_seed(37)
        torch.randn(1)
        nn.Linear(1, 1)
        info.update(torch=str(torch.__version__), status="isolation")
        info["isolation"] = isolate()
        data = json.load(sys.stdin)
        if Requirement is not None:
            for line in data["requirements"]:
                try:
                    dep = Requirement(line)
                except ValueError:
                    continue
                version = {"torch": torch.__version__, "numpy": np.__version__}.get(
                    dep.name.lower()
                )
                if version and not dep.specifier.contains(
                    str(version), prereleases=True
                ):
                    info.setdefault("versionWarnings", []).append(line)
        info["status"] = "source"
        with contextlib.redirect_stdout(io.StringIO()):
            run(data, info)
    except Exception as e:
        info["reason"] = (
            str(e)[:100]
            if isinstance(e, Unsupported)
            else type(e).__name__ + str(e)[:220]
        )
        if isinstance(e, NameError):
            info["reason"] = "unresolved " + str(e.name)[:60]
    json.dump(info, sys.stdout, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
