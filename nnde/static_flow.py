"""Optional provenance for the registration tree. No operators are executed here."""

import ast
import inspect
import textwrap


def _definition(fn):
    try:
        lines, start = inspect.getsourcelines(inspect.unwrap(fn))
        if sum(map(len, lines)) > 150_000:
            return None
        fn = ast.parse(textwrap.dedent("".join(lines))).body[0]
        if isinstance(fn, ast.FunctionDef):
            return ast.increment_lineno(fn, start - 1)
    except (
        OSError,
        TypeError,
        AttributeError,
        SyntaxError,
        ValueError,
        RecursionError,
    ):
        pass


def _truth(test, training, env=None):
    """Only fold predicates known from the instantiated module, never tensor values."""
    if (
        env
        and isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.ops[0], (ast.Eq, ast.NotEq))
        and isinstance(test.left, ast.Attribute)
        and isinstance(test.left.value, ast.Name)
        and test.left.value.id == "self"
        and isinstance(test.comparators[0], ast.Constant)
    ):
        k = ("literal", test.left.attr)
        if k in env:
            return (env[k] == test.comparators[0].value) == isinstance(
                test.ops[0], ast.Eq
            )
    if (
        env
        and isinstance(test, ast.Call)
        and isinstance(test.func, ast.Name)
        and test.func.id == "hasattr"
        and len(test.args) == 2
        and not test.keywords
    ):
        owner, field = test.args
        if (
            isinstance(owner, ast.Name)
            and owner.id == "self"
            and isinstance(field, ast.Constant)
            and type(field.value) is str
            and ("child", field.value) in env
            and env.get(("builtin", "hasattr"))
        ):
            return True
    if (
        env
        and isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.ops[0], (ast.Is, ast.IsNot))
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value is None
        and isinstance(test.left, ast.Attribute)
        and isinstance(test.left.value, ast.Name)
        and test.left.value.id == "self"
        and ("child", test.left.attr) in env
    ):
        return env["child", test.left.attr] == isinstance(test.ops[0], ast.IsNot)
    if (
        env
        and isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.In)
        and isinstance(test.left, ast.Constant)
        and isinstance(test.left.value, str)
    ):
        cursor = test.comparators[0]
        parts = []
        while isinstance(cursor, ast.Attribute):
            parts.append(cursor.attr)
            cursor = cursor.value
        if (
            isinstance(cursor, ast.Name)
            and cursor.id == "self"
            and parts[:2] == ["type", "device"]
            and len(parts) == 4
            and ("device", parts[3], parts[2]) in env
        ):
            return test.left.value in env["device", parts[3], parts[2]]
    if (
        env
        and isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.left, ast.Attribute)
        and isinstance(test.left.value, ast.Attribute)
        and isinstance(test.left.value.value, ast.Name)
        and test.left.value.value.id == "self"
        and test.left.value.attr == "config"
        and isinstance(test.comparators[0], ast.Constant)
    ):
        k = ("setting", test.left.attr)
        if k in env and isinstance(test.ops[0], (ast.Eq, ast.NotEq)):
            return (env[k] == test.comparators[0].value) == isinstance(
                test.ops[0], ast.Eq
            )
    if (
        env
        and isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.left, ast.Name)
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value is None
    ):
        if env.get(("omitted", test.left.id)) is True:
            if isinstance(test.ops[0], ast.IsNot):
                return False
            if isinstance(test.ops[0], ast.Is):
                return True
    if (
        env
        and isinstance(test, ast.Attribute)
        and isinstance(test.value, ast.Attribute)
        and isinstance(test.value.value, ast.Name)
        and test.value.value.id == "self"
        and test.value.attr == "config"
    ):
        return env.get(("config", test.attr))
    if (
        env
        and isinstance(test, ast.Attribute)
        and isinstance(test.value, ast.Name)
        and test.value.id == "self"
    ):
        v = env.get(("literal", test.attr))
        if type(v) is bool:
            return v
    if env and isinstance(test, ast.Name):
        return env.get(("bool", test.id))
    if (
        isinstance(test, ast.Attribute)
        and isinstance(test.value, ast.Name)
        and test.value.id == "self"
        and test.attr == "training"
        and type(training) is bool
    ):
        return training
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        value = _truth(test.operand, training, env)
        return None if value is None else not value
    if isinstance(test, ast.BoolOp):
        unknown = False
        for part in test.values:
            v = _truth(part, training, env)
            if v is None:
                unknown = True
                continue
            if v == isinstance(test.op, ast.Or):
                return v
        return None if unknown else v
    if isinstance(test, ast.Constant) and type(test.value) is bool:
        return test.value
    return None


def _may_exit(block, training):
    flags = {}
    for stmt in block:
        if isinstance(stmt, (ast.Continue, ast.Break, ast.Return)):
            return True
        if isinstance(stmt, ast.Assign):
            for name in stmt.targets:
                if isinstance(name, ast.Name):
                    flags["bool", name.id] = _truth(stmt.value, training, flags)
        if isinstance(stmt, ast.If):
            test = _truth(stmt.test, training, flags)
            if test is not False and _may_exit(stmt.body, training):
                return True
            if test is not True and _may_exit(stmt.orelse, training):
                return True
            if test is not False:
                flags.clear()
        elif isinstance(stmt, (ast.With, ast.Try, ast.Match, ast.While)):
            return True
    return False


def structural_flow(model, modules, supplied=None):
    """Use existing registration IDs. In particular, ModuleList order alone is not flow."""
    import torch
    from torch import nn

    ids = {m["path"]: i for i, m in enumerate(modules)}
    # Resolve shared registrations by object, never by a preferred path.
    registered = {id(m): ids[path] for path, m in model.named_modules() if path in ids}
    bodies = {}
    helpers = {}
    definitions = {}
    usages = {}
    # Edges between occurrences are a DAG, even when weights are reused.
    links = []
    conditional_sites = set()
    local_only = set()
    no_entry = set()
    skipped = set()
    invocations = {}
    iterated = set()
    referenced = set()
    remaining = 250000
    # Optional flags are a snapshot at registration, not proof of execution.

    guard_depth = inactive_depth = 0
    banks = {}
    for path, obj in model.named_modules():
        if type(obj) in (nn.ModuleList, nn.Sequential) and path in ids:
            banks[ids[path]] = [registered.get(id(v)) for v in obj._modules.values()]
    for path, obj in model.named_modules():
        if path not in ids or not obj._modules:
            continue
        cls = type(obj)
        idx_self = ids[path]
        # A container can serve purely as storage. Its own forward then
        # supplies no evidence of serial flow and would double count its children.
        inherited_sequence = (
            isinstance(obj, nn.Sequential)
            and cls.forward is nn.Sequential.forward
            and cls.__iter__ is nn.Sequential.__iter__
        )
        if inherited_sequence and idx_self in iterated and not usages.get(idx_self):
            continue
        if cls not in bodies:
            tree = definitions[cls] = _definition(cls.forward)
            bodies[cls] = tree.body if tree else None
        if not bodies[cls]:
            continue
        children = {
            name: registered[id(v)]
            for name, v in obj._modules.items()
            if id(v) in registered
        }
        if not children:
            continue
        # Registration alone cannot connect a local implementation to its
        # parent. Retain the local AST, but distinguish absent entry evidence.
        if (
            idx_self in no_entry
            and idx_self not in referenced
            and idx_self not in iterated
        ):
            local_only.add(idx_self)
        if modules[idx_self]["parent"] in local_only:
            local_only.add(idx_self)
        if not isinstance(obj, (nn.Sequential, nn.ModuleList, nn.ModuleDict)):
            # Opaque containers, dynamic lookups, aliases and helper methods
            # are not enough evidence to dismiss a branch.
            symbols = set()
            for owner in cls.__mro__:
                if owner is nn.Module:
                    break
                for name, fn in vars(owner).items():
                    if name == "__init__":
                        continue
                    if isinstance(fn, (classmethod, staticmethod)):
                        fn = fn.__func__
                    if isinstance(fn, property):
                        fn = fn.fget
                    if inspect.isfunction(fn):
                        code = getattr(inspect.unwrap(fn), "__code__", fn.__code__)
                        symbols.update(code.co_names)
                        symbols.update(k for k in code.co_consts if type(k) is str)
            if not symbols.intersection(
                {
                    "_modules",
                    "named_children",
                    "children",
                    "__dict__",
                    "modules",
                    "named_modules",
                    "__getattr__",
                    "get_submodule",
                    "getattr",
                    "__getattribute__",
                }
            ):
                separate = set()
                for attr, v in vars(obj).items():
                    if attr == "_modules":
                        continue
                    if type(v) in (list, tuple, dict):
                        separate.update(
                            id(child)
                            for child in (v.values() if type(v) is dict else v)
                        )
                for field, idx in children.items():
                    if (
                        field not in symbols
                        and id(obj._modules[field]) not in separate
                        and field.isidentifier()
                        and not modules[idx].get("aliases")
                    ):
                        no_entry.add(idx)

        def record(origin, dest, line):
            if len(links) < 20000:
                links.append(
                    (
                        origin,
                        dest,
                        line,
                        bool(guard_depth or origin in conditional_sites),
                        bool(inactive_depth),
                    )
                )

        def direct(node):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id == "self":
                    return children.get(node.attr)
            return None

        training = vars(obj).get("training")
        method = inspect.unwrap(cls.forward)
        local_symbols = getattr(method, "__globals__", {})
        if inspect.isfunction(method) and method.__closure__:
            # Nested classes can refer to imports in the enclosing function.
            local_symbols = dict(local_symbols)
            for key, cell in zip(method.__code__.co_freevars, method.__closure__):
                try:
                    local_symbols[key] = cell.cell_contents
                except ValueError:
                    local_symbols.pop(key, None)

        def namespace(node):
            if isinstance(node, ast.Name):
                return local_symbols.get(node.id)
            if isinstance(node, ast.Attribute):
                if node.attr == "nn" and namespace(node.value) is torch:
                    return nn
                if node.attr == "functional" and namespace(node.value) is nn:
                    return nn.functional
            return None

        active = set()
        # Do not traverse alternate implementations of a projection already
        # called in the outer body. Combining both can make a unique call
        # look shared, or bridge two otherwise independent call sites.
        outer_calls = {
            n.func.attr
            for n in ast.walk(definitions[cls])
            if isinstance(n, ast.Call) and direct(n.func) is not None
        }

        def sequence(it, env):
            if (
                isinstance(it, ast.Call)
                and not it.args
                and not it.keywords
                and isinstance(it.func, ast.Attribute)
                and it.func.attr in ("items", "values")
                and isinstance(it.func.value, ast.Name)
                and it.func.value.id == "self"
                and isinstance(obj, nn.ModuleDict)
                and inspect.getattr_static(cls, it.func.attr)
                is inspect.getattr_static(nn.ModuleDict, it.func.attr)
            ):
                ids_here = [children.get(name) for name in obj._modules]
                if None in ids_here:
                    return None
                return (
                    [(None, i) for i in ids_here]
                    if it.func.attr == "items"
                    else ids_here
                )
            if isinstance(it, ast.Name):
                if it.id == "self" and inherited_sequence:
                    return [children.get(name) for name in obj._modules]
                return banks.get(
                    env.get(("iterator", it.id)), env.get(("collection", it.id))
                )
            if (
                isinstance(it, ast.Attribute)
                and isinstance(it.value, ast.Name)
                and it.value.id == "self"
            ):
                seq = vars(obj).get(it.attr)
                if type(seq) in (tuple, list):
                    # Some collections are registered by add_module under
                    # alternative names. Check identity, not name similarity.
                    known = {
                        id(v): children.get(k)
                        for k, v in obj._modules.items()
                        if v is not None
                    }
                    return [known.get(id(v)) for v in seq]
            if direct(it) is None or type(obj._modules[it.attr]) not in (
                nn.ModuleList,
                nn.Sequential,
            ):
                return None
            return banks.get(direct(it))

        def helper(fn, args, values, env, skip, unpack=None, named=None):
            # Follow a bounded, local AST only. No model code or descriptor
            # is called to discover a definition.
            if not inspect.isfunction(fn) or fn in active or len(active) >= 4:
                return set()
            if fn not in helpers:
                helpers[fn] = _definition(fn)
            tree = helpers[fn]
            if not tree:
                return set()
            formal = (tree.args.posonlyargs + tree.args.args)[skip:]
            if len(args) > len(formal):
                return set()
            local = {
                k: v
                for k, v in env.items()
                if isinstance(k, tuple)
                and k[0]
                in ("config", "setting", "device", "child", "literal", "builtin")
            }
            if named:
                local.update(named)
            for param, arg, value in zip(formal, args, values):
                local[param.arg] = value
                bank = sequence(arg, env)
                if bank is not None:
                    local["collection", param.arg] = bank
            active.add(fn)
            try:
                return walk(tree.body, local, unpack) or set()
            finally:
                active.remove(fn)

        def callback_offset(fn):
            # Only recognize a wrapper that explicitly returns callback(*args).
            if not inspect.isfunction(fn):
                return None
            if fn not in helpers:
                helpers[fn] = _definition(fn)
            tree = helpers[fn]
            if (
                not tree
                or not tree.args.vararg
                or not tree.args.args
                or not isinstance(tree.body[-1], ast.Return)
            ):
                return None
            result = tree.body[-1].value
            args = tree.args.posonlyargs + tree.args.args
            if (
                isinstance(result, ast.Call)
                and isinstance(result.func, ast.Name)
                and result.func.id == args[0].arg
                and not result.keywords
                and len(result.args) == 1
                and isinstance(result.args[0], ast.Starred)
                and isinstance(result.args[0].value, ast.Name)
                and result.args[0].value.id == tree.args.vararg.arg
            ):
                return len(args)
            return None

        def pure(call, env, values):
            # Interpret only local straight-line tensor helpers. Keep distinct
            # tuple returns separate, including positional query/key transforms.
            nonlocal remaining
            if call.keywords or not values or not any(values) or len(active) >= 4:
                return None
            skip = 0
            if isinstance(call.func, ast.Name):
                fn = local_symbols.get(call.func.id)
            elif (
                isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == "self"
            ):
                fn = vars(cls).get(call.func.attr)
                skip = 1
            else:
                return None
            if (
                not inspect.isfunction(fn)
                or fn in active
                or fn.__module__ != cls.__module__
            ):
                return None
            if fn not in helpers:
                helpers[fn] = _definition(fn)
            tree = helpers[fn]
            if (
                not tree
                or not isinstance(tree.body[-1], ast.Return)
                or tree.decorator_list
            ):
                return None
            formal = (tree.args.posonlyargs + tree.args.args)[skip:]
            if len(values) > len(formal) or any(
                isinstance(a, ast.Starred) for a in call.args
            ):
                return None
            # No control-flow merging, attribute writes, or submodule calls.
            if any(
                isinstance(n, ast.Call) and direct(n.func) is not None
                for n in ast.walk(tree)
            ):
                return None
            local = {k.arg: v for k, v in zip(formal, values)}
            guards = []
            active.add(fn)
            try:
                for stmt in tree.body[:-1]:
                    remaining -= 1
                    if remaining < 0:
                        return None
                    if isinstance(stmt, ast.Expr) and isinstance(
                        stmt.value, ast.Constant
                    ):
                        continue
                    if (
                        isinstance(stmt, ast.If)
                        and not stmt.orelse
                        and len(stmt.body) == 1
                        and isinstance(stmt.body[0], ast.Return)
                    ):
                        guards.append(expr(stmt.body[0].value, local))
                        continue
                    if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
                        return None
                    target = stmt.targets[0]
                    if isinstance(target, ast.Name):
                        local[target.id] = expr(stmt.value, local)
                    elif (
                        isinstance(target, ast.Tuple)
                        and isinstance(stmt.value, ast.Attribute)
                        and stmt.value.attr == "shape"
                    ):
                        bind(target, set(), local)
                    else:
                        return None
                result = tree.body[-1].value
                if isinstance(result, (ast.Tuple, ast.List)):
                    return None if guards else [expr(x, local) for x in result.elts]
                return [expr(result, local).intersection(*guards)]
            finally:
                active.remove(fn)

        def expr(node, env, unpack=None):
            if isinstance(node, ast.IfExp):
                truth = _truth(node.test, training, env)
                if truth is not None:
                    return expr(node.body if truth else node.orelse, env)
                if isinstance(node.orelse, ast.Constant) and node.orelse.value is None:
                    return expr(node.body, env)
                return expr(node.body, env) & expr(node.orelse, env)
            if isinstance(node, ast.Name):
                return env.get(node.id, set())
            if isinstance(node, ast.Attribute) and node.attr in (
                "shape",
                "dtype",
                "device",
                "ndim",
                "layout",
            ):
                return set()
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
                ports = env.get(("slots", node.value.id))
                if ports is not None:
                    index = node.slice
                    if (
                        isinstance(index, ast.Constant)
                        and type(index.value) is int
                        and 0 <= index.value < len(ports)
                    ):
                        return ports[index.value]
                    return set()
            if isinstance(node, (ast.Attribute, ast.Subscript)):
                return expr(node.value, env)
            if isinstance(node, ast.Call):
                target = direct(node.func)
                if isinstance(node.func, ast.Subscript):
                    # Resolve literal ModuleList/ModuleDict ports only. No
                    # model __getitem__ or attribute getter is evaluated.
                    base = direct(node.func.value)
                    at = node.func.slice
                    if (
                        base in banks
                        and isinstance(at, ast.UnaryOp)
                        and isinstance(at.op, ast.USub)
                        and isinstance(at.operand, ast.Constant)
                        and type(at.operand.value) is int
                        and 0 < at.operand.value <= len(banks[base])
                    ):
                        target = banks[base][-at.operand.value]
                    elif (
                        base in banks
                        and isinstance(at, ast.Constant)
                        and type(at.value) is int
                    ):
                        group = banks[base]
                        if 0 <= at.value < len(group):
                            target = group[at.value]
                    elif (
                        base is not None
                        and isinstance(at, ast.Constant)
                        and type(at.value) is str
                    ):
                        group = obj._modules[node.func.value.attr]
                        if type(group) is nn.ModuleDict:
                            target = registered.get(id(group._modules.get(at.value)))
                if isinstance(node.func, ast.Name):
                    target = env.get(("iterator", node.func.id))
                values = [expr(x, env) for x in node.args]
                keyword_values = {k.arg: expr(k.value, env) for k in node.keywords}
                sources = set().union(*values, *keyword_values.values())
                if target is None and isinstance(node.func, ast.Name):
                    local_fn = env.get(("inline", node.func.id))
                    if (
                        local_fn
                        and local_fn not in active
                        and len(active) < 4
                        and not keyword_values
                    ):
                        params = local_fn.args.posonlyargs + local_fn.args.args
                        if len(values) == len(params):
                            local = env.copy()
                            for arg, val in zip(params, values):
                                local[arg.arg] = val
                                for sym in ("iterator", "slots", "inline", "function"):
                                    local.pop((sym, arg.arg), None)
                            active.add(local_fn)
                            try:
                                return expr(local_fn.body[-1].value, local, unpack)
                            finally:
                                active.remove(local_fn)
                    # A global leaf module can delegate to a tensor activation.
                    # Require the returned argument and callable identity in the AST.
                    obj_fn = namespace(node.func)
                    if (
                        isinstance(obj_fn, nn.Module)
                        and not obj_fn._modules
                        and len(values) == 1
                        and not keyword_values
                        and node.func.id not in env
                    ):
                        fn = type(obj_fn).forward
                        if fn not in helpers:
                            helpers[fn] = _definition(fn)
                        tree = helpers[fn]
                        if (
                            tree
                            and len(tree.body) == 1
                            and isinstance(tree.body[0], ast.Return)
                            and len(tree.args.args) == 2
                        ):
                            ret = tree.body[0].value
                            if (
                                isinstance(ret, ast.Call)
                                and isinstance(ret.func, ast.Attribute)
                                and isinstance(ret.func.value, ast.Name)
                                and ret.func.value.id == tree.args.args[0].arg
                                and len(ret.args) == 1
                                and isinstance(ret.args[0], ast.Name)
                                and ret.args[0].id == tree.args.args[1].arg
                                and any(
                                    vars(obj_fn).get(ret.func.attr) is f
                                    for f in (
                                        nn.functional.relu,
                                        nn.functional.gelu,
                                        nn.functional.silu,
                                        torch.tanh,
                                        torch.sigmoid,
                                    )
                                )
                            ):
                                return values[0]
                if target is not None:
                    if direct(node.func) is not None:
                        invocations[target] = node
                    referenced.add(target)
                    usages[target] = usages.get(target, 0) + 1
                    site = target, usages[target]
                    if inactive_depth:
                        skipped.add(site)
                    if guard_depth:
                        conditional_sites.add(site)
                    for src in sorted(sources):
                        record(src, site, node.lineno)
                    return {site}
                if (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr
                    in (
                        "chunk",
                        "split",
                        "flatten",
                        "transpose",
                        "reshape",
                        "squeeze",
                        "unsqueeze",
                        "permute",
                    )
                    and namespace(node.func.value) is torch
                ):
                    return values[0] if values else set()
                if isinstance(node.func, ast.Attribute) and node.func.attr in (
                    "unsqueeze",
                    "squeeze",
                    "expand",
                    "mean",
                    "repeat",
                    "flatten",
                    "masked_fill",
                    "type_as",
                    "view_as",
                    "reshape_as",
                    "expand_as",
                    "view",
                    "reshape",
                    "to",
                    "contiguous",
                    "float",
                    "transpose",
                    "permute",
                    "chunk",
                    "split",
                ):
                    return expr(node.func.value, env)
                if isinstance(node.func, ast.Attribute):
                    ns = node.func.value
                    prefix = namespace(ns)
                    op = node.func.attr
                    if prefix is torch and op == "where" and len(values) == 3:
                        return sources
                    if prefix is torch and op in (
                        "bmm",
                        "mm",
                        "matmul",
                        "add",
                        "mul",
                        "einsum",
                    ):
                        return sources
                    if values and (
                        (
                            prefix is nn.functional
                            and op
                            in (
                                "dropout",
                                "softmax",
                                "relu",
                                "gelu",
                                "silu",
                                "interpolate",
                                "softplus",
                                "adaptive_avg_pool1d",
                                "adaptive_avg_pool2d",
                                "adaptive_avg_pool3d",
                                "avg_pool1d",
                                "avg_pool2d",
                                "avg_pool3d",
                                "pad",
                            )
                        )
                        or (
                            prefix is torch
                            and op
                            in (
                                "softmax",
                                "tanh",
                                "sigmoid",
                                "flatten",
                                "exp",
                                "sum",
                                "abs",
                                "cumsum",
                            )
                        )
                    ):
                        return values[0]
                    if (
                        values
                        and op in ("bmm", "mm", "matmul")
                        and isinstance(ns, (ast.Name, ast.Subscript, ast.Call))
                    ):
                        return expr(ns, env) | values[0]
                if isinstance(node.func, ast.Attribute) and isinstance(
                    node.func.value, ast.Name
                ):
                    name = node.func.value.id
                    attr = node.func.attr
                    if (
                        values
                        and prefix is torch
                        and attr in ("cat", "stack", "chunk", "split")
                    ):
                        return values[0]
                    if attr == "apply" and not node.keywords:
                        fn = local_symbols.get(name)
                        if (
                            inspect.isclass(fn)
                            and issubclass(fn, torch.autograd.Function)
                            and fn.__module__ == cls.__module__
                        ):
                            raw = vars(fn).get("forward")
                            if isinstance(raw, staticmethod):
                                skip = int("setup_context" not in vars(fn))
                                return helper(
                                    raw.__func__, node.args, values, env, skip
                                )
                if (
                    isinstance(node.func, ast.Name)
                    and len(node.args) > 1
                    and isinstance(node.args[0], ast.Attribute)
                    and (offset := callback_offset(local_symbols.get(node.func.id)))
                    is not None
                ):
                    callback = node.args[0]
                    if (
                        isinstance(callback, ast.Attribute)
                        and isinstance(callback.value, ast.Name)
                        and callback.value.id == "self"
                    ):
                        return helper(
                            vars(cls).get(callback.attr),
                            node.args[offset:],
                            values[offset:],
                            env,
                            1,
                        )
                if (
                    isinstance(node.func, ast.Name)
                    and ("function", node.func.id) in env
                ):
                    fn = env["function", node.func.id]
                    if fn:
                        return helper(
                            fn, node.args, values, env, 0, unpack, keyword_values
                        )
                if (
                    isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "self"
                ):
                    fn = vars(cls).get(node.func.attr)
                    if (
                        isinstance(fn, (classmethod, staticmethod))
                        and fn.__func__ not in active
                        and fn.__func__.__module__ == cls.__module__
                    ):
                        return helper(
                            fn.__func__,
                            node.args,
                            values,
                            env,
                            int(isinstance(fn, classmethod)),
                            unpack,
                            keyword_values,
                        )
                    if inspect.isfunction(fn) and fn not in active:
                        if fn not in helpers:
                            helpers[fn] = _definition(fn)
                        body = helpers[fn]
                        children_called = (
                            {
                                x.func.attr
                                for x in ast.walk(body)
                                if isinstance(x, ast.Call)
                                and direct(x.func) is not None
                            }
                            if body
                            else set()
                        )
                        if (
                            body
                            and not children_called
                            and not body.decorator_list
                            and body.body
                            and isinstance(body.body[-1], ast.Return)
                        ):
                            # Preserve the identity of a tensor returned on every
                            # branch of a helper, including indexed in-place edits.
                            name = body.body[-1].value
                            if isinstance(name, ast.Name) and all(
                                (
                                    not isinstance(n, ast.Return)
                                    or isinstance(n.value, ast.Name)
                                    and n.value.id == name.id
                                )
                                and not (
                                    isinstance(n, ast.Name)
                                    and n.id == name.id
                                    and isinstance(n.ctx, (ast.Store, ast.Del))
                                )
                                and not isinstance(
                                    n, (ast.Yield, ast.YieldFrom, ast.AsyncFunctionDef)
                                )
                                for n in ast.walk(body)
                            ):
                                formals = (body.args.posonlyargs + body.args.args)[1:]
                                supplied = {a.arg: v for a, v in zip(formals, values)}
                                supplied.update(keyword_values)
                                if name.id in supplied:
                                    return supplied[name.id]
                        if children_called and children_called.isdisjoint(outer_calls):
                            return helper(
                                fn, node.args, values, env, 1, unpack, keyword_values
                            )
                parts = pure(node, env, values)
                if parts:
                    if unpack is not None:
                        unpack.extend(parts)
                    if len(parts) == 1:
                        return parts[0]
                # No assumptions about the return of an opaque function.
                return set()
            if isinstance(node, (ast.Tuple, ast.List, ast.BinOp)):
                return set().union(*(expr(x, env) for x in ast.iter_child_nodes(node)))
            if isinstance(node, ast.ListComp) and len(node.generators) == 1:
                gen = node.generators[0]
                if isinstance(gen.target, ast.Name):
                    return expr(node.elt, {**env, gen.target.id: expr(gen.iter, env)})
                if (
                    isinstance(gen.target, ast.Tuple)
                    and isinstance(gen.iter, ast.Call)
                    and isinstance(gen.iter.func, ast.Name)
                    and gen.iter.func.id == "zip"
                    and len(gen.target.elts) == len(gen.iter.args)
                ):
                    local = env.copy()
                    for key, value in zip(gen.target.elts, gen.iter.args):
                        bind(key, expr(value, env), local)
                    return expr(node.elt, local)
            return set()

        def bind(key, value, env):
            if isinstance(key, ast.Name):
                env.pop(("slots", key.id), None)
                env.pop(("omitted", key.id), None)
                env[key.id] = value
            elif isinstance(key, (ast.Tuple, ast.List)):
                for item in key.elts:
                    bind(item, value, env)

        def set_iter(key, slot, env):
            # Each item in zip is assigned afresh, including tensor inputs.
            # Never carry a previous iteration's local variable into this one.
            if isinstance(key, ast.Name):
                bind(key, set(), env)
                env.pop(("iterator", key.id), None)
                env.pop(("packed", key.id), None)
                env.pop(("bool", key.id), None)
                if isinstance(slot, tuple):
                    env["packed", key.id] = slot
                elif slot is not None:
                    env["iterator", key.id] = slot
            elif isinstance(key, (ast.Tuple, ast.List)):
                slots = (
                    slot
                    if isinstance(slot, tuple) and len(slot) == len(key.elts)
                    else [None] * len(key.elts)
                )
                for dst, item in zip(key.elts, slots):
                    set_iter(dst, item, env)

        def walk(block, env, unpack=None):
            nonlocal guard_depth, inactive_depth
            nonlocal remaining
            for stmt in block:
                remaining -= 1
                if remaining < 0:
                    env.clear()
                    return
                if isinstance(stmt, ast.FunctionDef) and not stmt.decorator_list:
                    # Only inline a local, straight-line, single-return expression.
                    statements = [
                        x
                        for x in stmt.body
                        if not (
                            isinstance(x, ast.Expr)
                            and isinstance(x.value, ast.Constant)
                        )
                    ]
                    if (
                        len(statements) == 1
                        and isinstance(statements[0], ast.Return)
                        and not stmt.args.vararg
                        and not stmt.args.kwarg
                    ):
                        env["inline", stmt.name] = stmt
                    continue
                if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                    parts = []
                    if isinstance(stmt.value, ast.Tuple):
                        parts = [expr(x, env) for x in stmt.value.elts]
                        value = set().union(*parts)
                    else:
                        value = expr(stmt.value, env, parts)
                        if isinstance(stmt.value, ast.Name):
                            parts = env.get(("slots", stmt.value.id)) or parts
                    for key in getattr(stmt, "targets", None) or [stmt.target]:
                        if (
                            isinstance(stmt.value, ast.Name)
                            and ("packed", stmt.value.id) in env
                        ):
                            set_iter(key, env["packed", stmt.value.id], env)
                            continue
                        if isinstance(key, ast.Name):
                            env.pop(("packed", key.id), None)
                            env.pop(("iterator", key.id), None)
                            env.pop(("function", key.id), None)
                            env.pop(("inline", key.id), None)
                            if isinstance(stmt.value, ast.Name):
                                fn = local_symbols.get(stmt.value.id)
                                if (
                                    inspect.isfunction(fn)
                                    and fn.__module__ == cls.__module__
                                ):
                                    env["function", key.id] = fn
                        if isinstance(key, ast.Name):
                            env["bool", key.id] = _truth(stmt.value, training, env)
                        if (
                            isinstance(key, (ast.Tuple, ast.List))
                            and len(parts) > 1
                            and len(parts) == len(key.elts)
                        ):
                            for dst, port in zip(key.elts, parts):
                                bind(dst, port, env)
                        elif isinstance(key, (ast.Tuple, ast.List)) and isinstance(
                            stmt.value, (ast.Tuple, ast.List)
                        ):
                            # Avoid cross-wiring independent tuple members.
                            bind(key, set(), env)
                        else:
                            bind(key, value, env)
                            if isinstance(key, ast.Name):
                                if len(parts) > 1:
                                    env["slots", key.id] = tuple(parts)
                                alias = direct(stmt.value)
                                if alias is not None:
                                    env["iterator", key.id] = alias
                elif isinstance(stmt, ast.Return):
                    if unpack is not None and isinstance(
                        stmt.value, (ast.List, ast.Tuple)
                    ):
                        unpack.extend(expr(x, env) for x in stmt.value.elts)
                        return set().union(*unpack)
                    return expr(stmt.value, env)
                elif isinstance(stmt, ast.Expr):
                    call = stmt.value
                    if (
                        isinstance(call, ast.Call)
                        and isinstance(call.func, ast.Attribute)
                        and call.func.attr in ("append", "extend")
                        and isinstance(call.func.value, ast.Name)
                        and len(call.args) == 1
                    ):
                        name = call.func.value.id
                        env[name] = env.get(name, set()) | expr(call.args[0], env)
                        continue
                    expr(stmt.value, env)
                elif isinstance(stmt, ast.If):
                    # A direct feature flag preserves the inactive arm. A compound
                    # predicate can also be disproved by one known operand.
                    flag_test = (
                        stmt.test.operand
                        if isinstance(stmt.test, ast.UnaryOp)
                        and isinstance(stmt.test.op, ast.Not)
                        else stmt.test
                    )
                    snapshot = (
                        isinstance(flag_test, ast.Attribute)
                        and isinstance(flag_test.value, ast.Name)
                        and flag_test.value.id == "self"
                        and flag_test.attr != "training"
                        and type(env.get(("literal", flag_test.attr))) is bool
                    )
                    known = None if snapshot else _truth(stmt.test, training, env)
                    if known is not None:
                        # A caller-omitted argument can enable other branches in
                        # a future run. Keep their local evidence as inactive.
                        if idx_self == 0 and any(
                            isinstance(n, ast.Name)
                            and env.get(("omitted", n.id)) is True
                            for n in ast.walk(stmt.test)
                        ):
                            guard_depth += 1
                            inactive_depth += 1
                            try:
                                walk(stmt.orelse if known else stmt.body, env.copy())
                            finally:
                                guard_depth -= 1
                                inactive_depth -= 1
                        output = walk(stmt.body if known else stmt.orelse, env)
                        if output is not None:
                            return output
                        continue
                    a, b = env.copy(), env.copy()
                    # Record alternative paths explicitly. Never execute a
                    # predicate or erase topology on account of an instance flag.
                    flag = _truth(stmt.test, training, env) if snapshot else None
                    for branch, scope, excluded in (
                        (stmt.body, a, flag is False),
                        (stmt.orelse, b, flag is True),
                    ):
                        guard_depth += 1
                        inactive_depth += excluded
                        try:
                            walk(branch, scope)
                        finally:
                            guard_depth -= 1
                            inactive_depth -= excluded
                    if flag is not None:
                        env.clear()
                        env.update(a if flag else b)
                        continue
                    for k in a.keys() | b.keys():
                        if isinstance(k, tuple) and k[0] in (
                            "bool",
                            "omitted",
                            "function",
                            "inline",
                            "slots",
                            "iterator",
                            "packed",
                            "setting",
                            "literal",
                            "builtin",
                            "device",
                            "child",
                            "config",
                        ):
                            env[k] = a.get(k) if a.get(k) == b.get(k) else None
                        if isinstance(k, str):
                            left, right = a.get(k), b.get(k)
                            # A conditional transform consumes the old value.
                            # Retain its outgoing path as conditional, without
                            # claiming a simultaneous bypass.
                            if (
                                not stmt.orelse
                                and left
                                and right
                                and left != right
                                and len(left) == 1
                                and left <= conditional_sites
                                and all(
                                    any(
                                        o == prev and d in left and not off
                                        for o, d, _, _, off in reversed(links[-256:])
                                    )
                                    for prev in right
                                )
                            ):
                                env[k] = left
                                continue
                            env[k] = (
                                left & right
                                if left and right and left != right
                                else left or right or set()
                            )
                elif isinstance(stmt, ast.For):
                    it, target = stmt.iter, stmt.target
                    index_name = None
                    if (
                        isinstance(it, ast.Call)
                        and isinstance(it.func, ast.Name)
                        and it.func.id == "enumerate"
                        and it.args
                        and isinstance(target, ast.Tuple)
                        and len(target.elts) == 2
                    ):
                        index_name = target.elts[0]
                        it, target = it.args[0], target.elts[1]
                    if isinstance(it, ast.Subscript) and isinstance(
                        it.slice, ast.Slice
                    ):
                        sl = it.slice
                        if (
                            sl.lower is None
                            and sl.step is None
                            and isinstance(sl.upper, ast.Attribute)
                        ):
                            # Only expand an exact, non-strided full slice.
                            config = vars(obj).get("config")
                            count = None
                            owner = sl.upper.value
                            if (
                                isinstance(owner, ast.Attribute)
                                and owner.attr == "config"
                                and isinstance(owner.value, ast.Name)
                                and owner.value.id == "self"
                                and hasattr(config, "__dict__")
                            ):
                                count = vars(config).get(sl.upper.attr)
                            if (
                                direct(it.value) is not None
                                and type(count) is int
                                and count == len(obj._modules[it.value.attr]._modules)
                            ):
                                it = it.value
                    if _may_exit(stmt.body, training):
                        env.clear()
                        continue
                    if (
                        isinstance(it, ast.Call)
                        and isinstance(it.func, ast.Name)
                        and it.func.id == "range"
                        and len(it.args) == 1
                        and isinstance(it.args[0], ast.Name)
                        and not any(
                            isinstance(x, ast.Call) and direct(x.func) is not None
                            for x in ast.walk(stmt)
                        )
                    ):
                        # A tensor recurrence summarized once. Do not invent
                        # an iteration count or module ordering.
                        set_iter(target, None, env)
                        walk(stmt.body, env)
                        continue
                    if (
                        isinstance(it, ast.Call)
                        and isinstance(it.func, ast.Name)
                        and it.func.id == "zip"
                    ):
                        seq = [sequence(x, env) for x in it.args]
                        lengths = [len(x) for x in seq if x is not None]
                        if (
                            it.args
                            and all(
                                isinstance(arg, (ast.List, ast.Tuple))
                                and not any(
                                    isinstance(x, ast.Starred) for x in arg.elts
                                )
                                for arg in it.args
                            )
                            and isinstance(target, ast.Tuple)
                            and len(target.elts) == len(it.args)
                        ):
                            for row in zip(*(arg.elts for arg in it.args)):
                                for key, arg in zip(target.elts, row):
                                    set_iter(key, direct(arg), env)
                                    if isinstance(key, ast.Name):
                                        env[key.id] = expr(arg, env)
                                walk(stmt.body, env)
                            continue
                        # Unknown iteration count. A local list of results from
                        # a map has a producer even when there is no known bank.
                        # Only expose the append, never a fictitious recurrence.
                        if (
                            not lengths
                            and not stmt.orelse
                            and not any(
                                isinstance(n, (ast.For, ast.While, ast.Try, ast.With))
                                for n in stmt.body
                            )
                        ):
                            outputs = {
                                n.value.func.value.id
                                for n in stmt.body
                                if isinstance(n, ast.Expr)
                                and isinstance(n.value, ast.Call)
                                and isinstance(n.value.func, ast.Attribute)
                                and n.value.func.attr == "append"
                                and isinstance(n.value.func.value, ast.Name)
                                and n.value.func.value.id in env
                            }
                            if outputs and any(
                                isinstance(n, ast.Call) and direct(n.func) is not None
                                for n in ast.walk(stmt)
                            ):
                                local = env.copy()
                                set_iter(target, None, local)
                                guard_depth += 1
                                try:
                                    walk(stmt.body, local)
                                finally:
                                    guard_depth -= 1
                                env.clear()
                                env.update({n: local.get(n, set()) for n in outputs})
                                continue
                        count = min(lengths, default=0)
                        for arg in it.args:
                            if isinstance(arg, (ast.List, ast.Tuple)):
                                count = min(count, len(arg.elts))
                        indices = [
                            tuple(x[i] if x else None for x in seq)
                            for i in range(min(count, 1025))
                        ]
                        for arg in it.args:
                            if direct(arg) != None:
                                iterated.add(direct(arg))
                    else:
                        indices = sequence(it, env)
                    if not indices or None in indices or len(indices) > 1024:
                        env.clear()
                        continue
                    if direct(it) is not None:
                        iterated.add(direct(it))
                    for idx in indices:
                        if remaining < 0:
                            return
                        if index_name is not None:
                            set_iter(index_name, None, env)
                        set_iter(target, idx, env)
                        walk(stmt.body, env)
                    set_iter(target, None, env)
                elif isinstance(stmt, ast.AugAssign) and isinstance(
                    stmt.target, ast.Name
                ):
                    env[stmt.target.id] = expr(stmt.target, env) | expr(stmt.value, env)
                    env.pop(("bool", stmt.target.id), None)
                elif isinstance(
                    stmt, (ast.AugAssign, ast.With, ast.Try, ast.While, ast.Match)
                ):
                    env.clear()

        initial = {("child", k): v is not None for k, v in obj._modules.items()}
        initial["builtin", "hasattr"] = local_symbols.get("hasattr", hasattr) is hasattr
        initial.update(
            {
                ("literal", k): v
                for k, v in vars(obj).items()
                if type(v) in (int, str, bool)
            }
        )
        for k, v in obj._modules.items():
            if v is not None:
                for name, param in v._parameters.items():
                    if param is not None:
                        initial["device", k, name] = param.device.type
        # Optional paths often store a plain None rather than registering
        # a module. Read only the snapshot, never arbitrary descriptors.
        for name, value in vars(obj).items():
            if value is None and not name.startswith("_"):
                initial.setdefault(("child", name), False)
        config = vars(obj).get("config")
        if hasattr(config, "__dict__"):
            initial.update(
                {("config", k): v for k, v in vars(config).items() if type(v) is bool}
            )
            initial.update(
                {
                    ("setting", k): v
                    for k, v in vars(config).items()
                    if type(v) in (str, int, bool)
                }
            )
            impl = vars(config).get("_attn_implementation_internal")
            if type(impl) is str:
                initial["setting", "_attn_implementation"] = impl
        # Only specialize omitted None defaults at one unambiguous call
        # site. An optional parameter supplied by the caller stays unknown.
        if idx_self == 0 and supplied is not None:
            argc, keys = supplied
            formal = definitions[cls].args
            pos = formal.posonlyargs + formal.args
            bound = {n.arg for n in pos[: argc + 1]} | keys
            for param, default in list(zip(pos[::-1], formal.defaults[::-1])) + list(
                zip(formal.kwonlyargs, formal.kw_defaults)
            ):
                if (
                    param.arg not in bound
                    and isinstance(default, ast.Constant)
                    and default.value is None
                ):
                    initial["omitted", param.arg] = True
        site = invocations.get(idx_self)
        if (
            site
            and usages.get(idx_self) == 1
            and not any(isinstance(a, ast.Starred) for a in site.args)
            and all(k.arg for k in site.keywords)
        ):
            tree = definitions[cls]
            if tree:
                formals = tree.args
                positional = formals.posonlyargs + formals.args
                passed = {a.arg for a in positional[: 1 + len(site.args)]} | {
                    k.arg for k in site.keywords
                }
                defaults = list(zip(positional[::-1], formals.defaults[::-1])) + list(
                    zip(formals.kwonlyargs, formals.kw_defaults)
                )
                for param, default in defaults:
                    if (
                        param.arg not in passed
                        and isinstance(default, ast.Constant)
                        and default.value is None
                    ):
                        initial["omitted", param.arg] = True
        walk(bodies[cls], initial)
    # A shared module is not a unique invocation. Linking all of its callers
    # through one vertex would create false dependencies between branches.
    counts = usages.copy()
    for m, _ in skipped:
        counts[m] -= 1
    guarded, inactive = set(), set()
    unique = []
    scoped = []
    graph = {}
    for a, b, line, guard, off in links:
        if off:
            if usages[a[0]] == usages[b[0]] == 1:
                unique.append([a[0], b[0], line])
                inactive.add(tuple(unique[-1]))
            continue
        graph.setdefault(b, []).append((a, line, guard))
        if counts[a[0]] == counts[b[0]] == 1 and a[0] != b[0]:
            unique.append([a[0], b[0], line])
            if guard:
                guarded.add(tuple(unique[-1]))
        else:
            scoped.append(
                dict(sites=[list(a), list(b)], lines=[line], conditional=guard)
            )
    result = dict(edges=unique, referenced=sorted(referenced))
    unbound = [
        e
        for e in unique
        if modules[e[0]]["parent"] in local_only
        and modules[e[1]]["parent"] in local_only
    ]
    if unbound:
        result["localOnly"] = unbound
    # The closest producer at the same level may feed a nested container.
    # Keep the whole path as evidence. Never draw a shortcut over its children.
    routes = []
    route_budget = 100000
    for end, parents in graph.items():
        parent = modules[end[0]]["parent"]
        if parent < 0:
            continue
        for start, line, guard in parents:
            container = modules[start[0]]["parent"]
            if (
                container < 0
                or modules[container]["parent"] != parent
                or container not in banks
            ):
                continue
            chain = [end, start]
            lines = [line]
            while len(chain) <= 1025 and len(routes) < 2048 and route_budget > 0:
                ins = graph.get(chain[-1], [])
                route_budget -= len(ins) + 1
                for src, at, flag in ins:
                    if len(routes) >= 2048:
                        break
                    if modules[src[0]]["parent"] == parent and src[0] != end[0]:
                        route_budget -= len(chain)
                        if route_budget < 0:
                            break
                        routes.append(
                            dict(
                                sites=[list(t) for t in [src] + chain[::-1]],
                                lines=[at] + lines[::-1],
                                conditional=guard or flag,
                            )
                        )
                prev = [e for e in ins if modules[e[0][0]]["parent"] == container]
                if len(prev) != 1:
                    break
                src, at, flag = prev[0]
                chain.append(src)
                lines.append(at)
                guard |= flag
    if scoped:
        result["callEdges"] = scoped
    if routes:
        result["routes"] = routes
    for key, items in (("conditional", guarded), ("inactive", inactive)):
        rows = [r for r in unique if tuple(r) in items]
        if rows:
            result[key] = rows
    if remaining < 0 or len(links) >= 20000 or len(routes) >= 2048 or route_budget <= 0:
        result["truncated"] = True
    return result
