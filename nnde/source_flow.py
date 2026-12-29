"""Static def-use analysis for a checkpoint and untrusted Python source.

A path alone is never an edge. Only syntax trees are inspected. No imports,
execution, synthesized classes, model callbacks or operator dispatch.
"""

import ast
from collections import defaultdict
from dataclasses import dataclass
from pathlib import PurePosixPath
from . import validate, source_semantics as sem


@dataclass(frozen=True)
class Ref:
    path: str


@dataclass(frozen=True)
class Flow:
    keys: tuple = ()


EMPTY = Flow()


def merge(*vals):
    keys = {}
    seen = set()

    def collect(val):
        if isinstance(val, Flow):
            keys.update(dict.fromkeys(val.keys))
        elif isinstance(val, (list, tuple)):
            if id(val) in seen:
                return
            seen.add(id(val))
            for v in val:
                collect(v)

    for v in vals:
        collect(v)
    return Flow(tuple(keys))


def attr(x):
    if isinstance(x, ast.Name):
        return x.id
    if isinstance(x, ast.Attribute):
        return x.attr
    return ""


class Definition:
    def __init__(self, node, path, url, body):
        self.path = path
        self.url = url
        self.lines = body
        self.name = node.name
        self.base = attr(node.bases[0]) if len(node.bases) == 1 else None
        self.full = path[:-3].replace("/", ".") + "." + node.name
        self.methods = {t.name: t for t in node.body if isinstance(t, ast.FunctionDef)}
        self.members = set()
        self.construct = {}
        for method in self.methods.values():
            for x in ast.walk(method):
                if (
                    isinstance(x, ast.Attribute)
                    and isinstance(x.value, ast.Name)
                    and x.value.id == "self"
                ):
                    self.members.add(x.attr)
                if method.name == "__init__" and isinstance(
                    x, (ast.Assign, ast.AnnAssign)
                ):
                    lhs = x.targets[0] if isinstance(x, ast.Assign) else x.target
                    if (
                        isinstance(lhs, ast.Attribute)
                        and isinstance(lhs.value, ast.Name)
                        and lhs.value.id == "self"
                        and isinstance(x.value, ast.Call)
                    ):
                        self.construct[lhs.attr] = attr(x.value.func)
        sem.describe(self)
        self.constructed = set(self.construct)
        if "__init__" in self.methods:
            for obj in ast.walk(self.methods["__init__"]):
                if (
                    isinstance(obj, ast.Attribute)
                    and isinstance(obj.ctx, ast.Store)
                    and isinstance(obj.value, ast.Name)
                    and obj.value.id == "self"
                ):
                    self.constructed.add(obj.attr)


def parse(docs):
    for url, (path, source) in docs.items():
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError, RecursionError):
            continue
        lines = source.splitlines()
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                yield Definition(node, path, url, lines)


class Budget(Exception):
    pass


class Analysis:
    def __init__(self, data, docs, declared, clues):
        self.data = data
        self.classes = list(parse(docs))
        self.bases = {}
        for cls in self.classes:
            if not cls.base:
                continue
            base = [
                c for c in self.classes if c.name == cls.base and c.path == cls.path
            ]
            if len(base) == 1:
                self.bases[cls] = base[0]
                cls.members.update(base[0].members)
                cls.constructed.update(base[0].constructed)
        self.declared = set(declared)
        self.clues = {s.lower() for s in clues}
        self.doc_count = len(docs)
        self.mods = []
        self.ids = {}
        self.children = defaultdict(dict)
        self.events = []
        self.calls = []
        self.lines = {}
        self.sources = {}
        self.guards = []
        self.stack = []
        self.skipped = set()
        self.fuel = 700000
        self.mass = defaultdict(int)
        self.param_paths = {}
        self.gaps = []
        self.matches = {}
        self.add("")
        for index, (key, v) in enumerate(data["weights"].items()):
            parts = key.split(".")
            if len(parts) > 60 or any(not s or len(s) > 200 for s in parts):
                raise ValueError("Invalid tensor key")
            path = ""
            for name in parts[:-1]:
                path = path + "." + name if path else name
                self.add(path)
            self.param_paths[key] = path
            for i in range(1, len(parts)):
                self.mass[".".join(parts[:i])] += 1
            self.mods[self.ids[path]]["tensors"].append(
                dict(
                    name=parts[-1],
                    shape=v["shape"],
                    dtype=v["dtype"],
                    key=key,
                    device=data["format"],
                    id=index,
                )
            )

    def add(self, path):
        if path in self.ids:
            return
        if len(self.mods) > 40000:
            raise ValueError("Module budget exceeded")
        parent, _, name = path.rpartition(".")
        self.mods.append(
            dict(
                name=name or self.data["repo"].split("/")[-1],
                path=path,
                parent=self.ids.get(parent, -1),
                type="Module",
                tensors=[],
                hf=True,
                config={},
            )
        )
        self.ids[path] = len(self.mods) - 1
        if path:
            self.children[parent][name] = path

    def bind(self, path, method, parent=None):
        cache = (path, method)
        if cache in self.matches:
            return self.matches[cache]
        names = set(self.children[path])
        if not names or not self.classes:
            return None
        self.fuel -= len(self.classes)
        if self.fuel < 0:
            raise Budget()
        hint = parent.construct.get(path.split(".")[-1]) if parent else None
        if parent and path.split(".")[-1].isdigit():
            hint = parent.elements.get(path.split(".")[-2]) if "." in path else None
        candidates = []
        total = sum(self.mass[x] for x in self.children[path].values())
        for cls in self.classes:
            if method not in cls.methods:
                continue
            params = {
                key.split(".")[0] for key in cls.parameters if key in self.param_paths
            }
            overlap = names & (cls.members | params)
            exact = not parent and any(
                cls.full == v or cls.full.endswith("." + v) for v in self.declared
            )
            if parent is None and self.declared and not exact:
                continue
            typed = bool(hint and hint == cls.name)
            covered = sum(self.mass[self.children[path][k]] for k in overlap)
            if not typed and covered * 2 < total:
                continue
            near = bool(
                parent
                and PurePosixPath(parent.path).parent == PurePosixPath(cls.path).parent
            )
            # One common field or a similarly named class is not an entry.
            if (
                not overlap
                or (parent is None and len(overlap) * 2 < len(names))
                or (
                    not exact
                    and not typed
                    and (
                        len(overlap) * 2 < len(names)
                        or (
                            len(overlap) < 2
                            and not (
                                len(names) == 1
                                and (near or (not parent and names <= cls.constructed))
                            )
                        )
                    )
                )
            ):
                continue
            score = (
                exact,
                typed,
                covered,
                len(overlap),
                len(overlap & cls.constructed),
                bool(parent and parent.path == cls.path),
                near,
                bool(
                    parent
                    and cls.path.split("/")[:-2]
                    and cls.path.split("/")[:-2] == parent.path.split("/")[:-2]
                ),
                any(t in cls.path.lower() for t in self.clues),
                -len(cls.constructed - names),
            )
            candidates.append((score, cls))
        candidates.sort(key=lambda t: t[0], reverse=True)
        if not candidates:
            if parent is None and self.declared:
                self.skipped.add(
                    "incompatible declaration · "
                    + ", ".join(sorted(self.declared))[:200]
                )
            return None
        top, cls = candidates[0]
        if len(candidates) > 1 and top == candidates[1][0]:
            if any(
                ast.dump(cls.methods[method]) != ast.dump(c.methods[method])
                for score, c in candidates[1:]
                if score == top
            ):
                self.skipped.add("ambiguous binding · " + (path or "root"))
                return None
        self.matches[cache] = cls
        return cls

    def emit(
        self, owner, call, node, label, value=EMPTY, kind="op", uncertain=False, arity=1
    ):
        if (
            len(self.events) >= 22000
            or len(self.calls) > 30000
            or len(value.keys) > 1024
        ):
            raise Budget()
        i = len(self.events)
        line = node.lineno if node else 0
        file = owner.path if owner else self.data["file"]
        if owner:
            self.sources[file] = owner.url
            self.lines[file + ":" + str(line)] = owner.lines[line - 1].strip()[:220]
        guards = list(self.guards[-5:])
        ev = dict(
            op=label,
            call=call,
            kind=kind,
            src=[file, line],
            inputs=list(value.keys),
            guards=guards,
            evidence=(
                "conditional"
                if guards or uncertain
                else "source-hint" if line else "inventory"
            ),
            outputs=[
                dict(
                    name=label + (" · " + str(n) if arity > 1 else ""),
                    shape=["?"],
                    dtype="?",
                    device="static",
                    inferred=True,
                )
                for n in range(arity)
            ],
        )
        if uncertain:
            ev["opaque"] = True
        self.events.append(ev)
        ports = tuple(Flow((f"{i}:{n}",)) for n in range(arity))
        return ports if arity > 1 else ports[0]

    def call(
        self, ref, method, args, kwargs, parent, owner, node, arity=1, base_cls=None
    ):
        path = ref.path
        if path not in self.ids:
            return EMPTY
        current = self.stack[-1][0] if self.stack else ""
        parts = (
            path.removeprefix(current + ".").split(".")
            if not current or path.startswith(current + ".")
            else []
        )
        ctor = sem.constructor(owner, parts, bool(self.children[path]))
        seq = sem.ctor_name(ctor) == "Sequential" and method == "forward"
        cls = (
            None
            if seq
            else base_cls
            or (
                owner
                if self.stack and self.stack[-1][0] == path and method in owner.methods
                else self.bind(path, method, owner)
            )
        )
        target = cls.methods.get(method) if cls else None
        label = self.mods[self.ids[path]]["name"]
        member = path.split(".")[-1]
        ctor_type = owner.construct.get(member) if owner else None
        if owner and member.isdigit() and "." in path:
            ctor_type = owner.elements.get(path.split(".")[-2])
        if ctor:
            ctor_type = sem.ctor_name(ctor)
        if self.mods[self.ids[path]].get("sourceOnly"):
            label = ctor_type or label
        if cls and label.isdigit():
            label = cls.name + " · " + label
        if cls and not base_cls:
            self.mods[self.ids[path]]["type"] = cls.name
        call = len(self.calls)
        self.calls.append(
            dict(
                parent=parent,
                name=label if method == "forward" else method,
                attr=path,
                module=self.ids[path],
                kind="module",
                guards=list(self.guards[-5:]),
                file=owner.path if owner else cls.path,
                method=method,
                line=node.lineno if node else target.lineno,
                run=1,
                definition=[cls.path, target.lineno] if cls else None,
            )
        )
        if owner:
            self.sources[owner.path] = owner.url
            self.lines[owner.path + ":" + str(node.lineno)] = owner.lines[
                node.lineno - 1
            ].strip()[:220]
        sources = merge(args, list(kwargs.values()))
        if not target and owner and method == "forward" and ctor_type == "Sequential":
            kids = self.children[path]
            if (
                len(args) == 1
                and kids
                and all(
                    k.isascii() and k.isdigit() and len(k) < 4 and str(int(k)) == k
                    for k in kids
                )
                and max(map(int, kids)) < 256
            ):
                self.mods[self.ids[path]]["type"] = "Sequential"
                item = args[0]
                ctor = ctor or owner.init.get(path.split(".")[-1])
                end = max(map(int, kids)) + 1
                if isinstance(ctor, ast.Call) and not any(
                    isinstance(a, ast.Starred) for a in ctor.args
                ):
                    end = max(end, min(len(ctor.args), 256))
                for i in range(end):
                    if str(i) not in kids:
                        # Parameterless steps are positions, not invented module types.
                        step = (
                            ctor.args[i]
                            if isinstance(ctor, ast.Call)
                            and len(ctor.args) == end
                            and not any(isinstance(a, ast.Starred) for a in ctor.args)
                            else None
                        )
                        label = (
                            attr(step.func)
                            if isinstance(step, ast.Call)
                            else "Sequential[" + str(i) + "]"
                        )
                        item = self.emit(
                            owner,
                            call,
                            step or ctor or node,
                            label,
                            merge(item),
                            uncertain=not step,
                        )
                        self.events[-1].update(
                            modulePath=path + "." + str(i),
                            moduleType=label,
                            parameterless=sem.weightless(label),
                        )
                        continue
                    item = self.call(
                        Ref(kids[str(i)]), "forward", [item], {}, call, owner, node
                    )
                return item
        if not target or (path, method, cls) in self.stack or len(self.stack) >= 24:
            if self.children[path]:
                self.skipped.add("opaque · " + path + "." + method)
            result = self.emit(
                owner,
                call,
                node,
                label if method == "forward" else method,
                sources,
                uncertain=bool(self.children[path]),
                arity=arity,
            )
            if method == "forward":
                self.events[-1].update(modulePath=path, moduleType=ctor_type or label)
                if sem.weightless(ctor_type or "") and not self.mass[path]:
                    self.events[-1]["parameterless"] = True
                if ctor_type:
                    self.mods[self.ids[path]]["type"] = ctor_type
            return result
        start = len(self.events)
        guard_count = len(self.guards)
        self.stack.append((path, method, cls))
        env = {"self": ref}
        params = target.args.posonlyargs + target.args.args
        if params and params[0].arg == "self":
            params = params[1:]
        if parent < 0:
            count = len(params) - len(target.args.defaults)
            for param in params[: max(1, count)] + [
                p
                for p, d in zip(target.args.kwonlyargs, target.args.kw_defaults)
                if d is None
            ]:
                env[param.arg] = self.emit(cls, call, param, param.arg, kind="input")
        else:
            env.update({p.arg: v for p, v in zip(params, args)})
            env.update(kwargs)
        frame = Frame(self, cls, call, env)
        self.sources[cls.path] = cls.url
        self.lines[cls.path + ":" + str(target.lineno)] = cls.lines[
            target.lineno - 1
        ].strip()[:220]
        result = frame.block(target.body)
        self.stack.pop()
        del self.guards[guard_count:]
        if frame.returns:
            ret = frame.returns
            if all(isinstance(v, tuple) and len(v) == len(ret[0]) for v in ret):
                result = tuple(merge(*vs) for vs in zip(*ret))
            else:
                result = merge(*ret)
        if len(self.events) == start and frame.returns and merge(result).keys:
            return result
        if len(self.events) == start or (not merge(result).keys and sources.keys):
            if parent < 0:
                return EMPTY
            return self.emit(
                owner,
                call,
                node,
                label if method == "forward" else method,
                sources,
                uncertain=True,
                arity=arity,
            )
        return result

    def inventory(self, path, parent):
        mid = self.ids[path]
        m = self.mods[mid]
        idx = len(self.calls)
        self.calls.append(
            dict(
                parent=parent,
                name=m["name"],
                attr=path,
                module=mid,
                kind="module",
                file=self.data["file"],
                method="inventory",
                line=0,
                run=1,
            )
        )
        if not self.children[path]:
            self.emit(None, idx, None, m["name"])
        for child in self.children[path].values():
            self.inventory(child, idx)

    def build(self):
        entry = ""
        root = self.bind(entry, "forward")
        while (
            not root
            and len(self.children[entry]) == 1
            and not self.mods[self.ids[entry]]["tensors"]
        ):
            entry = next(iter(self.children[entry].values()))
            root = self.bind(entry, "forward")
        if root:
            self.skipped.discard(
                "incompatible declaration · " + ", ".join(sorted(self.declared))[:200]
            )
        results = []
        if root:
            result = self.call(Ref(entry), "forward", [], {}, -1, None, None)
            results = list(merge(result).keys)
            reached = set()
            for i, event in enumerate(self.events):
                if event["kind"] == "input" or any(
                    int(key.split(":")[0]) in reached for key in event["inputs"]
                ):
                    reached.add(i)
            if not any(
                e["inputs"]
                and i in reached
                and (
                    self.calls[e["call"]]["module"] != self.ids[entry]
                    or any(
                        "parameterModule" in self.events[int(k.split(":")[0])]
                        for k in e["inputs"]
                    )
                )
                for i, e in enumerate(self.events)
            ):
                root = None
        if not root:
            self.calls = []
            self.events = []
            self.lines = {}
            self.sources = {}
            results = []
            self.inventory("", -1)
        referenced = {c["module"] for c in self.calls if c["method"] != "inventory"}
        referenced.update(
            e["parameterModule"] for e in self.events if "parameterModule" in e
        )
        h = dict(
            id=self.data["id"],
            revision=self.data["revision"],
            file=self.data["file"],
            weights=len(self.data["weights"]),
            arch=root.name if root else self.data["format"],
            structureOnly=not root,
            inventory=not root,
            languageOutput=False,
            sections=[],
            uncertain=[],
            audit=self.data["audit"],
            source=root.url if root else None,
            linked=sum(bool(e["src"][1]) for e in self.events),
            sourceMap=self.sources,
            analysis=dict(
                sourceFiles=self.doc_count,
                prefix=entry if root else None,
                entry=root.full + ".forward" if root else None,
                declared=bool(root and self.declared),
                declarations=sorted(self.declared),
                gaps=self.gaps if root else [],
                unbound=sorted({e["unbound"] for e in self.events if "unbound" in e}),
                loops=[
                    dict(
                        path=c["attr"],
                        containers=c.get("containers", []),
                        count=c["iterations"],
                        site=[c["file"], c["line"]],
                    )
                    for c in self.calls
                    if "iterations" in c
                ],
                entryLine=root.methods["forward"].lineno if root else None,
                bindings=len(self.matches) if root else 0,
                conditional=sum(e["evidence"] == "conditional" for e in self.events),
                reads=sum(len(e["inputs"]) for e in self.events),
                opaque=sorted(self.skipped)[:80],
                uncalled=sum(
                    bool(m["tensors"]) and i not in referenced
                    for i, m in enumerate(self.mods)
                ),
            ),
        )
        doc = dict(
            version=2,
            name=self.data["id"],
            sourceKind="hypothesis",
            engine="Python AST · 静态路径" if root else "HF · 仅参数结构",
            hf=h,
            calls=self.calls,
            modules=self.mods,
            lines=self.lines,
            events=self.events,
            results=results,
            sample=0,
            warnings=[],
        )
        validate(doc)
        return doc


def name_of(node):
    try:
        return ast.unparse(node)[:110]
    except (RecursionError, ValueError):
        return "?"


def combine(a, b):
    if a is b or (not isinstance(a, (list, tuple)) and a == b):
        return a
    if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b):
        return tuple(combine(x, y) for x, y in zip(a, b))
    return merge(a, b)


class Frame:
    def __init__(self, model, owner, call, env):
        self.g = model
        self.owner = owner
        self.call = call
        self.env = env
        self.returns = []

    def reference(self, node):
        if isinstance(node, ast.Name):
            value = self.env.get(node.id)
            if isinstance(value, Ref):
                return value
        elif isinstance(node, (ast.Attribute, ast.Subscript)):
            base = self.reference(node.value)
            if base is None:
                return None
            if isinstance(node, ast.Attribute):
                field = node.attr
                if base == self.env.get("self"):
                    # Only fill explicit weight-free positions. Checkpoint keys
                    # alone cannot tell us the length of a dynamic list.
                    ctor = self.owner.init.get(field)
                    steps = sem.literal_steps(ctor)
                    if steps and len(steps) <= 256:
                        parent = (base.path + "." + field).lstrip(".")
                        if parent in self.g.ids or all(
                            sem.weightless(sem.ctor_name(x)) for x in steps
                        ):
                            self.g.add(parent)
                            for i, step in enumerate(steps):
                                ty = sem.ctor_name(step)
                                path = parent + "." + str(i)
                                if sem.weightless(ty) and path not in self.g.ids:
                                    self.g.add(path)
                                    self.g.mods[self.g.ids[path]].update(
                                        type=ty, sourceOnly=True
                                    )
            elif isinstance(node.slice, ast.Constant):
                field = str(node.slice.value)
            elif (idx := sem.index(node.slice, self.env)) is not None:
                if idx < 0:
                    idx += len(self.g.children[base.path])
                field = str(idx)
            else:
                return None
            if field in self.g.children[base.path]:
                return Ref(self.g.children[base.path][field])
        return None

    def op(self, node, label, val, arity=1, opaque=False):
        return self.g.emit(
            self.owner, self.call, node, label, val, arity=arity, uncertain=opaque
        )

    def expr(self, node, arity=1):
        self.g.fuel -= 1
        if self.g.fuel < 0:
            raise Budget()
        if node is None:
            return EMPTY
        if isinstance(node, ast.Name):
            return self.env.get(node.id, EMPTY)
        if isinstance(node, ast.Constant):
            return node.value if type(node.value) in (int, bool, str) else EMPTY
        if isinstance(node, (ast.Tuple, ast.List)):
            values = [self.expr(a) for a in node.elts]
            return tuple(values) if isinstance(node, ast.Tuple) else values
        if isinstance(node, ast.Dict):
            return merge(*[self.expr(x) for x in node.values])
        if isinstance(node, (ast.Attribute, ast.Subscript)):
            if (
                isinstance(node, ast.Subscript)
                and sem.field(node.value)
                and isinstance(node.slice, ast.Constant)
                and node.slice.value in self.g.param_paths
            ):
                key = node.slice.value
                result = self.op(node, key, EMPTY)
                self.g.events[-1].update(
                    parameterModule=self.g.ids[self.g.param_paths[key]],
                    parameterKey=key,
                )
                return result
            ref = self.reference(node)
            if ref is not None:
                return ref
            base = self.expr(node.value)
            if (
                isinstance(node, ast.Subscript)
                and isinstance(node.slice, ast.Slice)
                and isinstance(base, (list, tuple, Ref))
            ):
                seq = self.series(node)
                if seq is not None:
                    return list(seq)
                return self.gap(node, "slice", name_of(node))
            if isinstance(node, ast.Subscript) and isinstance(base, (list, tuple)):
                position = sem.index(node.slice, self.env)
                if position is not None and -len(base) <= position < len(base):
                    return base[position]
                try:
                    key = ast.literal_eval(node.slice)
                    if type(key) == int:
                        return base[key]
                except (ValueError, IndexError, TypeError):
                    pass
            if isinstance(node, ast.Attribute) and node.attr in (
                "device",
                "shape",
                "dtype",
                "ndim",
            ):
                return EMPTY
            return merge(base)
        if isinstance(node, ast.IfExp):
            self.g.guards.append(name_of(node.test))
            left = self.expr(node.body)
            self.g.guards[-1] = "not " + name_of(node.test)
            right = self.expr(node.orelse)
            self.g.guards.pop()
            return self.join(node, left, right)
        if isinstance(node, ast.BinOp):
            a, b = self.expr(node.left), self.expr(node.right)
            value = merge(a, b)
            if merge(a).keys and merge(b).keys:
                return self.op(node, type(node.op).__name__, value)
            return value
        if isinstance(node, ast.Call):
            name = attr(node.func)
            base = node.func.value if isinstance(node.func, ast.Attribute) else None
            if name in ("size", "dim", "numel", "len", "is_floating_point"):
                return EMPTY
            if name in ("reversed", "zip", "enumerate", "list", "tuple") and isinstance(
                node.func, ast.Name
            ):
                seq = self.series(node)
                if seq is not None:
                    return list(seq) if name == "list" else tuple(seq)
            target = self.reference(node.func)
            owner = self.reference(base)
            args = [self.expr(x) for x in node.args]
            kwargs = {k.arg: self.expr(k.value) for k in node.keywords if k.arg}
            if (
                isinstance(base, ast.Call)
                and attr(base.func) == "super"
                and not base.args
            ):
                base_cls = self.g.bases.get(self.owner)
                if base_cls and name in base_cls.methods:
                    return self.g.call(
                        self.env["self"],
                        name,
                        args,
                        kwargs,
                        self.call,
                        self.owner,
                        node,
                        arity,
                        base_cls,
                    )
            if (
                isinstance(node.func, ast.Subscript)
                and target is None
                and self.reference(node.func.value)
            ):
                return self.gap(node, "index", name_of(node.func), arity)
            if target is not None:
                return self.g.call(
                    target, "forward", args, kwargs, self.call, self.owner, node, arity
                )
            if owner is not None:
                same = owner == self.env["self"]
                if (same and name in self.owner.methods) or (
                    not same and self.g.bind(owner.path, name, self.owner)
                ):
                    return self.g.call(
                        owner, name, args, kwargs, self.call, self.owner, node, arity
                    )
                if not same and name not in ("to", "float", "half", "type_as"):
                    return self.g.call(
                        owner, name, args, kwargs, self.call, self.owner, node, arity
                    )
            receiver = self.expr(base) if base is not None and not owner else EMPTY
            if name == "append" and isinstance(receiver, list) and args:
                receiver.append(merge(args[0]))
                return EMPTY
            if name == "reverse" and isinstance(receiver, list):
                receiver.reverse()
                return EMPTY
            if (
                name == "extend"
                and isinstance(receiver, list)
                and args
                and isinstance(args[0], (list, tuple))
            ):
                if len(receiver) + len(args[0]) > 256 or any(
                    v is receiver for v in args[0]
                ):
                    raise Budget()
                receiver.extend(args[0])
                return EMPTY
            val = merge(receiver, args, list(kwargs.values()))
            if owner and (
                name in self.owner.construct
                or (
                    owner == self.env["self"]
                    and val.keys
                    and name not in self.owner.methods
                )
            ):
                result = self.op(node, name, val, arity, True)
                if name not in self.g.children[owner.path]:
                    ev = self.g.events[-1]
                    declared = self.owner.init.get(name)
                    ty = sem.ctor_name(declared)
                    ev.update(
                        modulePath=(owner.path + "." + name).lstrip("."),
                        moduleType=ty or name,
                    )
                    if sem.weightless(ty):
                        ev.update(parameterless=True, opaque=False)
                    else:
                        ev["unbound"] = name_of(node.func)
                return result
            if not val.keys:
                return EMPTY
            if name in sem.FUNCTIONS:
                result = self.op(node, name, val, arity)
                self.g.events[-1]["functional"] = True
                return result
            if name in ("zeros_like", "ones_like", "empty_like", "full_like") and args:
                return self.op(node, name, merge(args[1:]), arity)
            if (
                arity > 1
                or sum(bool(merge(a).keys) for a in [receiver, *args, *kwargs.values()])
                > 1
                or any(isinstance(a, Ref) for a in args)
                or name in ("stack", "cat", "concat", "concatenate")
            ):
                return self.op(node, name or "call", val, arity, True)
            return val
        if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
            if len(node.generators) == 1 and not node.generators[0].ifs:
                gen = node.generators[0]
                seq = self.series(gen.iter)
                if seq is not None:
                    saved = self.env
                    self.env = saved.copy()
                    parts = []
                    for x in seq:
                        self.assign(gen.target, x)
                        parts.append(self.expr(node.elt))
                    self.env = saved
                    return parts
            return merge(*[self.expr(t.iter) for t in node.generators])
        return merge(
            *[
                self.expr(t)
                for t in ast.iter_child_nodes(node)
                if isinstance(t, ast.expr)
            ]
        )

    def assign(self, key, val):
        if isinstance(key, ast.Name):
            self.env[key.id] = val
            if isinstance(val, Flow) and len(val.keys) == 1 and key.id != "_":
                idx, port = map(int, val.keys[0].split(":"))
                out = self.g.events[idx]["outputs"][port]
                if self.g.events[idx]["kind"] != "input" and "variable" not in out:
                    out.update(variable=key.id, name=key.id)
        elif isinstance(key, ast.Subscript) and isinstance(key.value, ast.Name):
            target = key.value.id
            base = self.env.get(target)
            if (
                isinstance(base, list)
                and (idx := sem.index(key.slice, self.env)) is not None
                and -len(base) <= idx < len(base)
            ):
                base[idx] = merge(val)
            else:
                values = merge(base, val, self.expr(key.slice))
                if values.keys:
                    self.env[target] = self.op(key, "IndexWrite", values, opaque=True)
        elif isinstance(key, (ast.Tuple, ast.List)):
            for i, k in enumerate(key.elts):
                item = (
                    val[i]
                    if isinstance(val, (tuple, list)) and i < len(val)
                    else merge(val)
                )
                self.assign(k, item)

    def gap(self, node, reason, name, arity=1):
        # A fresh, unknown producer cuts the path. In particular, no read
        # connects the old value of a loop-carried variable to its consumers.
        i = len(self.g.events)
        marker = dict(
            reason=reason, name=name, source=[self.owner.path, node.lineno], event=i
        )
        self.g.gaps.append(marker)
        value = self.op(node, "? · " + name, EMPTY, arity, True)
        self.g.events[i]["gap"] = marker
        return value

    def invalidate(self, stmt, reason, rest):
        self.g.skipped.add(f"{reason} · {self.owner.path}:{stmt.lineno}")
        writes = [k for k in sem.mutations(stmt) if k in self.env or k != "_"]
        if (
            isinstance(stmt, ast.For)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id not in self.env
        ):
            writes = [k for k in writes if k != stmt.target.id]
        used = {
            n.id
            for part in rest
            for n in ast.walk(part)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
        }
        for name in writes:
            if name not in used and name not in self.env:
                # A statement nested in a branch may write a name read
                # after the branch. Keep that boundary in the enclosing scope.
                fn = self.owner.methods.get(self.g.stack[-1][1])
                if not fn or not any(
                    isinstance(t, ast.Name)
                    and t.id == name
                    and isinstance(t.ctx, ast.Load)
                    and t.lineno > stmt.end_lineno
                    for t in ast.walk(fn)
                ):
                    continue
                used.add(name)
            old = self.env.get(name)
            if name not in used and not merge(old).keys:
                continue
            unknown = self.gap(stmt, reason, name)
            if isinstance(old, list) and sem.append_only(stmt, name):
                self.env[name] = old + [unknown]
            else:
                self.env[name] = unknown

    def series(self, node):
        """Concretize finite container iteration, never tensor contents."""
        self.g.fuel -= 1
        if self.g.fuel < 0:
            raise Budget()
        ref = self.reference(node)
        if ref:
            kids = self.g.children[ref.path]
            if (
                not kids
                or len(kids) > 256
                or set(kids) != set(map(str, range(len(kids))))
            ):
                return None
            return [Ref(kids[str(i)]) for i in range(len(kids))]
        if isinstance(node, ast.Name):
            v = self.env.get(node.id)
            if isinstance(v, (list, tuple)) and len(v) <= 256:
                if any(
                    isinstance(t, Flow)
                    and any(
                        self.g.events[int(k.split(":")[0])].get("gap") for k in t.keys
                    )
                    for t in v
                ):
                    return None
                return list(v)
        if isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) <= 256:
            seq = [
                self.env.get(t.id) if isinstance(t, ast.Name) else self.reference(t)
                for t in node.elts
            ]
            if all(v is not None for v in seq):
                return seq
        if isinstance(node, ast.Subscript):
            seq = self.series(node.value)
            sl = sem.bounded_slice(node.slice, self.env)
            return seq[sl] if seq is not None and sl is not None else None
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            return None
        name = node.func.id
        if name in self.env:
            return None
        if name == "zip" and node.args and len(node.args) <= 32:
            series = [self.series(x) for x in node.args]
            if any(s is None for s in series):
                return None
            if node.keywords:
                if any(
                    k.arg != "strict" or not isinstance(k.value, ast.Constant)
                    for k in node.keywords
                ):
                    return None
                if node.keywords[0].value.value and len(set(map(len, series))) != 1:
                    return None
            return list(zip(*series))
        if name == "range" and 1 <= len(node.args) <= 3:
            ints = [sem.index(x, self.env) for x in node.args]
            if all(t is not None and abs(t) <= 4096 for t in ints) and not (
                len(ints) == 3 and not ints[2]
            ):
                seq = range(*ints)
                return list(seq) if len(seq) <= 256 else None
        if name in ("reversed", "list", "tuple", "enumerate") and node.args:
            seq = self.series(node.args[0])
            if seq is None:
                return None
            if name == "enumerate":
                start = (
                    node.args[1]
                    if len(node.args) > 1
                    else node.keywords[0].value if node.keywords else None
                )
                offset = sem.index(start, self.env) if start else 0
                if offset is not None:
                    return list(enumerate(seq, offset))
            elif len(node.args) == 1:
                return seq[::-1] if name == "reversed" else seq
        return None

    def loop(self, stmt):
        if stmt.orelse or any(
            isinstance(n, (ast.Break, ast.Continue)) for n in ast.walk(stmt)
        ):
            return False
        expr = stmt.iter
        bounds = sem.counted(self, stmt)
        if bounds:
            refs, values = bounds
            paths = [ref.path for ref in refs]
        elif any(
            isinstance(n, ast.Name)
            and isinstance(self.env.get(n.id), list)
            and n.id in sem.mutations(stmt)
            for n in ast.walk(expr)
        ):
            return False
        else:
            if isinstance(expr, ast.Call) and attr(expr.func) == "range":
                return False
            values = self.series(expr)
            if values is None:
                return False
            paths = []
            for n in ast.walk(expr):
                ref = self.reference(n)
                if (
                    ref
                    and ref.path
                    and ref.path not in paths
                    and self.g.children[ref.path]
                ):
                    paths.append(ref.path)
        if not values:
            return True

        def fits(key, value):
            return (
                not isinstance(key, (ast.Tuple, ast.List))
                or isinstance(value, (tuple, list))
                and len(key.elts) == len(value)
                and all(fits(k, v) for k, v in zip(key.elts, value))
            )

        if not all(fits(stmt.target, v) for v in values):
            return False
        prev = self.call
        if paths:
            self.call = len(self.g.calls)
            label = " + ".join(p.split(".")[-1] for p in paths)
            self.g.calls.append(
                dict(
                    parent=prev,
                    name=label + " × " + str(len(values)),
                    iterations=len(values),
                    attr=paths[0],
                    containers=paths,
                    module=self.g.ids[paths[0]],
                    kind="module",
                    file=self.owner.path,
                    method="for",
                    line=stmt.lineno,
                    run=1,
                )
            )
            self.g.lines[self.owner.path + ":" + str(stmt.lineno)] = self.owner.lines[
                stmt.lineno - 1
            ].strip()[:220]
        iterations = []
        for value in values:
            self.assign(stmt.target, value)
            start = len(self.g.events)
            stopped = self.block(stmt.body)
            iterations.append([start, len(self.g.events)])
            if stopped is not None:
                break
        if paths:
            self.g.calls[self.call].update(
                iterationSpans=iterations, iterations=len(iterations)
            )
        if stopped is not None:
            self.call = prev
            return stopped
        self.call = prev
        return True

    def join(self, stmt, a, b):
        if a is b or (not isinstance(a, (list, tuple)) and a == b):
            return a
        if isinstance(a, list) and isinstance(b, list):
            if len(a) == len(b):
                return [self.join(stmt, x, y) for x, y in zip(a, b)]
            return [merge(a, b)]
        if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b):
            return tuple(self.join(stmt, x, y) for x, y in zip(a, b))
        x, y = merge(a), merge(b)
        if not x.keys or not y.keys or x == y:
            return merge(x, y)
        result = self.op(stmt, "φ", merge(x, y), opaque=True)
        self.g.events[-1].update(
            opaque=False,
            alternatives=[list(x.keys), list(y.keys)],
            predicate=name_of(stmt.test),
        )
        return result

    def branch(self, stmt):
        flags = self.env
        test = stmt.test
        if isinstance(test, ast.Name) and type(flags.get(test.id)) == bool:
            return self.block(stmt.body if flags[test.id] else stmt.orelse)
        if (
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and isinstance(test.comparators[0], ast.Constant)
            and test.comparators[0].value is None
            and self.reference(test.left)
        ):
            if isinstance(test.ops[0], (ast.Is, ast.IsNot)):
                return self.block(
                    stmt.body if isinstance(test.ops[0], ast.IsNot) else stmt.orelse
                )

        def side(block, prefix):
            self.env = {
                k: list(v) if isinstance(v, list) else v for k, v in flags.items()
            }
            depth = len(self.g.guards)
            self.g.guards.append(prefix + name_of(test))
            stopped = self.block(block)
            del self.g.guards[depth:]
            return self.env, stopped

        a, first = side(stmt.body, "")
        b, second = side(stmt.orelse, "not ")
        if first is not None:
            self.env = b
            if not isinstance(stmt.body[-1], ast.Raise):
                self.g.guards.append("not " + name_of(test))
        elif second is not None:
            self.env = a
            self.g.guards.append(name_of(test))
        else:
            self.env = {
                k: self.join(stmt, a.get(k, EMPTY), b.get(k, EMPTY))
                for k in sorted(a.keys() | b.keys())
            }
        if first is not None and second is not None:
            return combine(first, second)
        return None

    def block(self, stmts):
        for pos, stmt in enumerate(stmts):
            self.g.fuel -= 1
            if self.g.fuel < 0:
                raise Budget()
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                keys = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                count = (
                    len(keys[0].elts)
                    if isinstance(keys[0], (ast.List, ast.Tuple))
                    else 1
                )
                val = self.expr(stmt.value, count)
                for key in keys:
                    self.assign(key, val)
            elif isinstance(stmt, ast.AugAssign):
                v = merge(self.expr(stmt.target), self.expr(stmt.value))
                self.assign(
                    stmt.target,
                    self.op(stmt, type(stmt.op).__name__, v) if len(v.keys) > 1 else v,
                )
            elif isinstance(stmt, ast.Return):
                v = self.expr(stmt.value)
                self.returns.append(v)
                return v
            elif isinstance(stmt, ast.Raise):
                return EMPTY
            elif isinstance(stmt, ast.If):
                prev = self.call
                # Present alternatives under their predicate, with their
                # internal reads still attached to the original statements.
                if stmt.orelse and all(
                    any(
                        isinstance(x, ast.Call)
                        and isinstance(x.func, ast.Attribute)
                        and self.reference(x.func.value)
                        for part in arm
                        for x in ast.walk(part)
                    )
                    for arm in (stmt.body, stmt.orelse)
                ):
                    self.call = len(self.g.calls)
                    self.g.calls.append(
                        dict(
                            parent=prev,
                            name="if " + name_of(stmt.test),
                            attr=self.env["self"].path,
                            module=self.g.ids[self.env["self"].path],
                            kind="module",
                            file=self.owner.path,
                            method="if",
                            line=stmt.lineno,
                            run=1,
                            guards=list(self.g.guards[-5:]),
                        )
                    )
                    self.g.lines[self.owner.path + ":" + str(stmt.lineno)] = (
                        self.owner.lines[stmt.lineno - 1].strip()[:220]
                    )
                stopped = self.branch(stmt)
                self.call = prev
                if stopped is not None:
                    return stopped
            elif isinstance(stmt, ast.For):
                status = self.loop(stmt)
                if status is not True and status is not False:
                    return status
                if status is False:
                    self.invalidate(stmt, "loop", stmts[pos + 1 :])
            elif isinstance(stmt, ast.With):
                stopped = self.block(stmt.body)
                if stopped is not None:
                    return stopped
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                self.expr(stmt.value)
            elif isinstance(stmt, (ast.Try, ast.While, ast.Match)):
                self.invalidate(stmt, "control", stmts[pos + 1 :])
        return None


def graph(data, docs, declared=(), clues=()):
    try:
        return Analysis(data, docs, declared, clues).build()
    except (Budget, RecursionError, TypeError, IndexError, ValueError, KeyError) as exc:
        doc = Analysis(data, {}, (), ()).build()
        doc["hf"]["analysis"]["opaque"] = ["analysis stopped · " + type(exc).__name__]
        doc["warnings"].append("源码分析中断，仅保留结构")
        return doc
