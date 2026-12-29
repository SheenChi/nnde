"""Bounded source evidence shared by class resolution and loop lowering."""

import ast
import json
import re


def entries(metadata):
    # Distinguish model loaders from tokenizers, config types and arbitrary
    # class references in comments or parameter values.
    result = set()
    for path, text in metadata.items():
        if path.endswith(".json"):
            try:
                c = json.loads(text)
            except (ValueError, RecursionError):
                continue
            if not isinstance(c, dict):
                continue
            mapped = c.get("auto_map")
            models = (
                {
                    v
                    for k, v in mapped.items()
                    if k.startswith("AutoModel") and isinstance(v, str)
                }
                if isinstance(mapped, dict)
                else set()
            )
            arch = c.get("architectures")
            names = (
                {s for s in arch if isinstance(s, str)}
                if isinstance(arch, list)
                else set()
            )
            if names and models:
                common = {s for s in models if s.split(".")[-1] in names}
                if not common:
                    return {"<conflict>"}
                models = common
            result.update(models or names)
            groups = [c, c.get("model")]
            for section in groups:
                if isinstance(section, dict):
                    for k in ("_target_", "class_path", "model_class", "path"):
                        v = section.get(k)
                        if isinstance(v, str) and re.fullmatch(
                            r"(?:\w+\.)+[A-Z]\w*", v
                        ):
                            result.add(v)
        else:
            result.update(
                re.findall(
                    r"""(?m)^\s*(?:model\.)?(?:_target_|target|model_class|class_path|path)\s*[:=]\s*["']?((?:\w+\.)+[A-Z]\w*)\b""",
                    text,
                )
            )
    return result


def field(x):
    if (
        isinstance(x, ast.Attribute)
        and isinstance(x.value, ast.Name)
        and x.value.id == "self"
    ):
        return x.attr


def describe(cls):
    cls.parameters = set()
    cls.init = {}
    cls.counts = {}
    cls.elements = {}
    cls.appended = {}
    for method in cls.methods.values():
        for n in ast.walk(method):
            if (
                isinstance(n, ast.Subscript)
                and field(n.value)
                and isinstance(n.slice, ast.Constant)
                and type(n.slice.value) is str
            ):
                cls.parameters.add(n.slice.value)
    init = cls.methods.get("__init__")
    if not init:
        return
    # Only unconditional assignments to attributes of this instance.
    for s in init.body:
        if not isinstance(s, (ast.AnnAssign, ast.Assign)):
            continue
        lhs = s.target if isinstance(s, ast.AnnAssign) else s.targets[0]
        pairs = [(lhs, s.value)]
        if (
            isinstance(lhs, (ast.Tuple, ast.List))
            and isinstance(s.value, (ast.Tuple, ast.List))
            and len(lhs.elts) == len(s.value.elts)
        ):
            pairs = zip(lhs.elts, s.value.elts)
        for target, value in pairs:
            key = field(target)
            if key:
                cls.init[key] = value
                if isinstance(value, ast.Call):
                    cls.construct[key] = getattr(
                        value.func, "attr", getattr(value.func, "id", "")
                    )
        if (
            isinstance(lhs, ast.Name)
            and isinstance(s.value, ast.List)
            and not s.value.elts
        ):
            cls.appended[lhs.id] = None
    for stmt in init.body:
        if not isinstance(stmt, ast.For) or stmt.orelse:
            continue
        for step in stmt.body:
            if isinstance(step, ast.Expr) and isinstance(step.value, ast.Call):
                call = step.value
                if (
                    isinstance(call.func, ast.Attribute)
                    and call.func.attr == "append"
                    and len(call.args) == 1
                    and isinstance(call.args[0], ast.Call)
                ):
                    key = field(call.func.value) or getattr(call.func.value, "id", None)
                    if key and (
                        cls.construct.get(key) == "ModuleList" or key in cls.appended
                    ):
                        cls.appended[key] = (
                            call.args[0] if cls.appended.get(key) is None else False
                        )
        it = stmt.iter
        if (
            not isinstance(it, ast.Call)
            or not isinstance(it.func, ast.Name)
            or it.func.id != "range"
            or len(it.args) != 1
        ):
            continue
        if any(isinstance(n, (ast.Break, ast.Continue)) for n in ast.walk(stmt)):
            continue
        for part in stmt.body:
            if not isinstance(part, ast.Expr) or not isinstance(part.value, ast.Call):
                continue
            call = part.value
            if (
                not isinstance(call.func, ast.Attribute)
                or call.func.attr != "append"
                or len(call.args) != 1
            ):
                continue
            key = field(call.func.value)
            if cls.construct.get(key) != "ModuleList":
                continue
            cls.counts[key] = it.args[0]
            if isinstance(call.args[0], ast.Call):
                fn = call.args[0].func
                cls.elements[key] = getattr(fn, "attr", getattr(fn, "id", ""))
    for key, ctor in cls.init.items():
        if (
            cls.construct.get(key) != "ModuleList"
            or not isinstance(ctor, ast.Call)
            or len(ctor.args) != 1
        ):
            continue
        seq = ctor.args[0]
        if (
            not isinstance(seq, (ast.ListComp, ast.GeneratorExp))
            or len(seq.generators) != 1
        ):
            continue
        it = seq.generators[0]
        if (
            it.ifs
            or not isinstance(it.iter, ast.Call)
            or not isinstance(it.iter.func, ast.Name)
            or it.iter.func.id != "range"
            or len(it.iter.args) != 1
        ):
            continue
        cls.counts[key] = it.iter.args[0]
        if isinstance(seq.elt, ast.Call) and isinstance(seq.elt.func, ast.Name):
            cls.elements[key] = seq.elt.func.id


def index(x, env):
    if isinstance(x, ast.Name) and type(env.get(x.id)) is int:
        return env[x.id]
    if isinstance(x, ast.Constant) and type(x.value) is int:
        return x.value
    if isinstance(x, ast.UnaryOp) and isinstance(x.op, ast.USub):
        t = index(x.operand, env)
        if t is not None:
            return -t
    if isinstance(x, ast.BinOp) and isinstance(x.op, (ast.Add, ast.Sub)):
        a, b = index(x.left, env), index(x.right, env)
        if a is not None and b is not None:
            return a + b if isinstance(x.op, ast.Add) else a - b


def counted(frame, stmt):
    if not isinstance(stmt.target, ast.Name):
        return None
    it = stmt.iter
    if (
        not isinstance(it, ast.Call)
        or not isinstance(it.func, ast.Name)
        or it.func.id != "range"
        or not 1 <= len(it.args) <= 3
    ):
        return None
    accesses = []
    for part in stmt.body:
        for n in ast.walk(part):
            if (
                isinstance(n, ast.Subscript)
                and isinstance(n.slice, ast.Name)
                and n.slice.id == stmt.target.id
            ):
                ref = frame.reference(n.value)
                if ref and ref not in accesses:
                    accesses.append(ref)
    if not accesses:
        return None
    args = []
    for expr in it.args:
        v = index(expr, frame.env)
        if (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Name)
            and expr.func.id == "len"
            and len(expr.args) == 1
        ):
            ref = frame.reference(expr.args[0])
            if ref:
                v = len(frame.g.children[ref.path])
        if field(expr):
            orig = frame.owner.init.get(field(expr))
            v = index(orig, {})
            if v is None:
                for ref in accesses:
                    bound = frame.owner.counts.get(ref.path.split(".")[-1])
                    if bound and (
                        ast.dump(expr) == ast.dump(bound)
                        or (
                            isinstance(orig, ast.Name)
                            and ast.dump(orig) == ast.dump(bound)
                        )
                    ):
                        v = len(frame.g.children[ref.path])
        if v is None or abs(v) > 4096:
            return None
        args.append(v)
    if len(args) == 3 and not args[2]:
        return None
    indices = range(*args)
    if len(indices) > 256:
        return None
    for ref in accesses:
        keys = frame.g.children[ref.path]
        if set(keys) != set(map(str, range(len(keys)))) or any(
            str(i) not in keys for i in indices
        ):
            return None
    return accesses, indices


def mutations(stmt):
    writes = set()
    for n in ast.walk(stmt):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            writes.add(n.id)
        if (
            isinstance(n, ast.Subscript)
            and isinstance(n.ctx, ast.Store)
            and isinstance(n.value, ast.Name)
        ):
            writes.add(n.value.id)
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and isinstance(n.func.value, ast.Name)
            and n.func.attr
            in (
                "append",
                "extend",
                "reverse",
                "insert",
                "update",
                "add",
                "pop",
                "clear",
                "copy_",
                "scatter_",
            )
        ):
            writes.add(n.func.value.id)
    return sorted(writes)


def append_only(stmt, name):
    found = False
    for n in ast.walk(stmt):
        if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store):
            return False
        if (
            isinstance(n, ast.Subscript)
            and isinstance(n.value, ast.Name)
            and n.value.id == name
            and isinstance(n.ctx, ast.Store)
        ):
            return False
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and isinstance(n.func.value, ast.Name)
            and n.func.value.id == name
        ):
            if n.func.attr not in ("append", "extend"):
                return False
            found = True
    return found


def ctor_name(ctor):
    if not isinstance(ctor, ast.Call):
        return ""
    return getattr(ctor.func, "attr", getattr(ctor.func, "id", ""))


def constructor(cls, parts, has_children):
    """Look through literal nesting, homogeneous comprehensions and appends."""
    if not cls or not parts:
        return None
    node = cls.init.get(parts[0])
    for pos, part in enumerate(parts):
        if pos:
            if not part.isdigit() or len(part) > 5 or not isinstance(node, ast.Call):
                return None
            args = node.args
            if not args and pos == 1:
                node = cls.appended.get(parts[0])
            elif (
                len(args) == 1
                and isinstance(args[0], ast.Starred)
                and isinstance(args[0].value, ast.Name)
            ):
                node = cls.appended.get(args[0].value.id)
            elif len(args) == 1 and isinstance(
                (
                    getattr(args[0], "value", None)
                    if isinstance(args[0], ast.Starred)
                    else args[0]
                ),
                (ast.ListComp, ast.GeneratorExp),
            ):
                comp = args[0].value if isinstance(args[0], ast.Starred) else args[0]
                node = comp.elt
            elif (
                len(args) == 1
                and isinstance(args[0], (ast.Tuple, ast.List))
                and int(part) < len(args[0].elts)
            ):
                node = args[0].elts[int(part)]
            elif int(part) < len(args) and not any(
                isinstance(a, ast.Starred) for a in args
            ):
                node = args[int(part)]
            else:
                return None
        if isinstance(node, ast.IfExp) and (has_children or pos + 1 < len(parts)):
            seq = [x for x in (node.body, node.orelse) if ctor_name(x) == "Sequential"]
            if len(seq) == 1:
                node = seq[0]
    return node if isinstance(node, ast.Call) else None


def bounded_slice(node, env):
    if not isinstance(node, ast.Slice):
        return None
    bounds = []
    for part in (node.lower, node.upper, node.step):
        value = index(part, env)
        if part is not None and value is None:
            return None
        bounds.append(value)
    return slice(*bounds) if bounds[-1] != 0 else None


# Recognize explicit function and tensor calls even with one incoming edge.
FUNCTIONS = frozenset(
    """relu relu_ relu6 leaky_relu gelu prelu silu sigmoid tanh softplus softmax log_softmax dropout dropout2d layer_norm group_norm batch_norm normalize linear embedding conv1d conv2d conv3d conv_transpose1d conv_transpose2d conv_transpose3d flatten unflatten squeeze unsqueeze transpose permute reshape view expand repeat pad interpolate upsample pixel_shuffle pixel_unshuffle max_pool1d max_pool2d max_pool3d avg_pool1d avg_pool2d avg_pool3d adaptive_max_pool1d adaptive_max_pool2d adaptive_max_pool3d adaptive_avg_pool1d adaptive_avg_pool2d adaptive_avg_pool3d cat stack concat concatenate split unbind chunk einsum matmul bmm mm sum mean max min prod sqrt square var std pow norm log exp where gather scatter index_select masked_fill maximum minimum argpartition argmax topk""".split()
)


def weightless(ty):
    return ty in {
        "ReLU",
        "ReLU6",
        "GELU",
        "Dropout",
        "Dropout1d",
        "Dropout2d",
        "Dropout3d",
        "SiLU",
        "Sigmoid",
        "Tanh",
        "Identity",
        "PixelShuffle",
        "PixelUnshuffle",
        "Softmax",
        "Flatten",
        "Unflatten",
        "Upsample",
        "LeakyReLU",
        "Hardswish",
        "Softplus",
        "LogSoftmax",
        "ELU",
        "SELU",
        "Mish",
        "Hardsigmoid",
    } or ty.startswith(("AvgPool", "MaxPool", "AdaptiveAvgPool", "AdaptiveMaxPool"))


def literal_steps(ctor):
    if ctor_name(ctor) == "Sequential" and not any(
        isinstance(x, ast.Starred) for x in ctor.args
    ):
        return ctor.args
    if (
        ctor_name(ctor) == "ModuleList"
        and len(ctor.args) == 1
        and isinstance(ctor.args[0], (ast.Tuple, ast.List))
    ):
        return ctor.args[0].elts
    return []
