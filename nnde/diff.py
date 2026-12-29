"""Compare full eager tensors with ONNX Runtime outputs. Only summaries leave RAM."""

from collections import Counter, defaultdict
import math
from pathlib import Path
import re
import numpy as np

from . import validate
from .onnx_io import summary

# Match operator semantics, never values. No nearest-value or shape-only matching.
OPS = {
    "Conv": "convolution _convolution conv1d conv2d conv3d",
    "BatchNormalization": "batch_norm native_batch_norm _native_batch_norm_legit_no_training",
    "Relu": "relu",
    "LeakyRelu": "leaky_relu",
    "Sigmoid": "sigmoid",
    "AveragePool": "avg_pool1d avg_pool2d avg_pool3d",
    "MaxPool": "max_pool2d max_pool2d_with_indices max_pool1d max_pool3d",
    "GlobalAveragePool": "adaptive_avg_pool2d _adaptive_avg_pool2d",
    "Gemm": "linear addmm",
    "MatMul": "matmul bmm mm",
    "Transpose": "permute transpose t",
    "Add": "add",
    "Sub": "sub",
    "Mul": "mul",
    "Div": "div",
    "Pow": "pow",
    "ReduceMean": "mean",
    "ReduceSum": "sum",
    "Concat": "cat",
    "Expand": "expand",
    "Reshape": "view reshape _unsafe_view",
    "Flatten": "flatten",
    "Squeeze": "squeeze",
    "Unsqueeze": "unsqueeze",
    "Slice": "slice",
    "Tanh": "tanh",
    "Softmax": "softmax _softmax",
    "Gelu": "gelu",
    "Sqrt": "sqrt",
    "LayerNormalization": "layer_norm native_layer_norm",
    "Gather": "embedding index_select",
    "Erf": "erf",
    "Exp": "exp",
    "Log": "log",
    "Abs": "abs",
    "Where": "where",
    "Split": "split split_with_sizes chunk",
    "TopK": "topk",
    "Max": "maximum",
    "Min": "minimum",
}
ALIASES = {a: k for k, names in OPS.items() for a in names.split()}


def _kind(e):
    return ALIASES.get(e["op"].split(".")[0].rstrip("_"))


def _scope(n):
    parts = n.name.strip("/").split("/")[:-1]
    path = []
    for part in parts:
        fields = part.split(".")
        if path and fields[0] == path[-1] and len(fields) > 1:
            fields = fields[1:]
        path.extend(fields)
    return ".".join(path)


def _path(doc, e):
    i = e["call"]
    while i >= 0:
        c = doc["calls"][i]
        if "module" in c:
            return doc["modules"][c["module"]]["path"]
        i = c["parent"]
    return ""


def _align(doc, g, feeds):
    events = doc["events"]
    paired = {}
    used = set()
    outgoing = defaultdict(list)
    children = defaultdict(list)
    scopes = defaultdict(list)
    for n in g.node:
        if n.domain not in ("", "ai.onnx"):
            continue
        for x in set(n.input):
            if x:
                outgoing[x].append(n)
        scopes[_scope(n), n.op_type].append(n)
    labels = [(_path(doc, e), _kind(e)) for e in events]
    counts = Counter(labels)
    for i, e in enumerate(events):
        for k in set(e["inputs"]):
            children[k].append(i)
    for i, name in enumerate(feeds):
        paired[f"{i}:0"] = (name, "input", "Input", name)
        used.add(name)
    skipped = {}
    for i, e in enumerate(events):
        k = f"{i}:0"
        if k in paired or not e["outputs"] or e["kind"] == "input":
            continue
        path, op = labels[i]
        if not op:
            continue
        known = [paired[v][0] for v in e["inputs"] if v in paired]

        def possible(n):
            return bool(
                n.output
                and n.output[0]
                and n.output[0] not in used
                and n.op_type == op
                and all(x in n.input for x in known)
            )

        adjacent = [n for n in outgoing[known[0]] if possible(n)] if known else []
        scoped = [n for n in scopes[path, op] if possible(n)] if path else []
        method = "edge"
        # Fan-out ambiguity must not be "resolved" by a traversal order.
        if len(adjacent) == 1:
            n = adjacent[0]
            if path and _scope(n) and _scope(n) != path and scopes[path, op]:
                continue
        elif len(scoped) == 1 and (
            known or counts[path, op] == 1 and len(scopes[path, op]) == 1
        ):
            n = scoped[0]
            method = "scope+edge" if known else "scope"
        else:
            continue
        keys = [k]
        if op == "Conv" and len(children[k]) == 1:
            j = children[k][0]
            if (
                labels[j][1] == "BatchNormalization"
                and len(n.input) >= 3
                and not any(
                    t.op_type == "BatchNormalization" for t in outgoing[n.output[0]]
                )
            ):
                # Folded convolutions are only comparable AFTER normalization.
                keys = [f"{j}:0"]
                skipped[k] = keys[0]
                method = "fold"
        if op in ("Split", "TopK"):
            if len(n.output) != len(e["outputs"]):
                continue
            keys = [f"{i}:{j}" for j in range(len(n.output))]
        for key, name in zip(keys, n.output):
            if name:
                paired[key] = (name, method, n.op_type, n.name)
                used.add(name)
    # The caller supplies the output contract (default is positional).
    return paired, skipped


def measure(a, b, atol, rtol):
    """Strict finite comparison with the PyTorch value as reference."""
    row = dict(size=int(a.size), status="ok")
    if a.shape != b.shape:
        return {**row, "status": "shape"}
    if a.dtype.kind not in "buif" or b.dtype.kind not in "buif":
        return {**row, "status": "unsupported"}
    if not a.size:
        return {**row, "maxAbs": 0.0, "mae": 0.0, "bad": 0}
    x = a.reshape(-1).astype(np.float64)
    y = b.reshape(-1).astype(np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    with np.errstate(invalid="ignore", over="ignore"):
        err = np.abs(x - y)
        mask = ~ok | (err > atol + rtol * np.abs(x))
    if a.dtype.kind in "bui" and b.dtype.kind in "bui":
        mask = a.reshape(-1).astype(object) != b.reshape(-1).astype(object)
    bad = int(np.count_nonzero(mask))
    if bad:
        row["status"] = "value" if ok.all() else "nonfinite"

    def num(v):
        return float(v) if np.isfinite(v) else None

    err[~ok] = 0
    # Keep integer deltas exact even beyond float64's consecutive integer range.
    if a.dtype.kind in "bui" and b.dtype.kind in "bui":
        err = np.abs(
            a.reshape(-1).astype(object) - b.reshape(-1).astype(object)
        ).astype(np.float64)
    maximum = num(err.max()) if ok.any() else None
    mae = num(err[ok].mean()) if ok.any() else None
    ix = (
        int(np.argmax(~ok))
        if not ok.all()
        else int(np.argmax(np.where(mask, err, -1) if bad else err))
    )

    def scalar(z):
        t = z.flat[ix].item()
        if isinstance(t, int) and abs(t) > 2**53:
            return str(t)
        return t if math.isfinite(t) else str(t)

    cosine = None
    if ok.all():
        sx, sy = np.max(np.abs(x)), np.max(np.abs(y))
        if sx and sy:
            u, v = x / sx, y / sy
            cosine = float(
                np.clip(
                    np.sum(u * v) / math.sqrt(np.sum(u * u) * np.sum(v * v)), -1.0, 1.0
                )
            )
    return {
        **row,
        "cosine": cosine,
        "maxAbs": maximum,
        "mae": mae,
        "bad": bad,
        "index": [int(v) for v in np.unravel_index(ix, a.shape)],
        "pt": scalar(a),
        "ort": scalar(b),
    }


def compare(
    model,
    args,
    onnx_path,
    *,
    atol=1e-4,
    rtol=1e-4,
    side=4,
    input_names=None,
    output_names=None,
    limit_mib=512,
):
    """Run an eval module and an ONNX file on identical positional tensor inputs."""
    import torch, onnx, onnxruntime as ort
    from .trace import capture

    if not 0 <= side <= 64 or not 0 < limit_mib:
        raise ValueError("Invalid snapshot size or activation budget")
    if not all(math.isfinite(v) and v >= 0 for v in (atol, rtol)):
        raise ValueError("Invalid tolerance")
    if any(m.training for m in model.modules()):
        raise ValueError("Call model.eval() before comparison")
    if (
        not isinstance(args, (tuple, list))
        or not args
        or not all(torch.is_tensor(a) for a in args)
        or len(set(map(id, args))) != len(args)
    ):
        raise ValueError("Expected distinct positional tensor inputs")
    proto = onnx.load(str(onnx_path))
    g = proto.graph
    params = {v.name for v in g.initializer}
    names = [v.name for v in g.input if v.name not in params]
    results = [v.name for v in g.output]

    def order(seq, over):
        if over is None:
            return seq
        if sorted(seq) != sorted(over):
            raise ValueError("Expected ONNX port names " + str(seq))
        return list(over)

    names = order(names, input_names)
    results = order(results, output_names)
    if len(names) != len(args):
        raise ValueError("ONNX expects " + str(names))
    arrays = {}
    remaining = limit_mib * 1024**2

    def observe(k, t):
        nonlocal remaining
        if (
            not torch.is_tensor(t)
            or t.layout != torch.strided
            or t.is_quantized
            or t.is_meta
        ):
            return
        size = t.numel() * t.element_size()
        if size > remaining:
            raise ValueError(
                "PyTorch activation budget exceeded. Use a smaller batch or raise limit_mib."
            )
        try:
            x = t.detach().cpu().numpy()
        except (TypeError, RuntimeError):
            return
        arrays[k] = x.copy()
        remaining -= size

    with torch.inference_mode():
        _, d = capture(
            model, tuple(t.detach().clone() for t in args), side=side, observe=observe
        )
    if len(d["results"]) != len(results) or not all(d["results"]):
        raise ValueError("Output count or type mismatch")
    paired, folded = _align(d, g, names)
    for k, name in zip(d["results"], results):
        if k in paired and paired[k][0] != name and paired[k][0] in results:
            raise ValueError(
                "Conflicting outputs. Supply output_names in PyTorch order."
            )
        if k in paired and paired[k][0] == name:
            paired[k] = (name, "output", *paired[k][2:])
        else:
            paired[k] = (name, "output", "Output", name)
    if any(
        k not in arrays for k in [*d["results"], *(f"{i}:0" for i in range(len(names)))]
    ):
        raise ValueError(
            "Unobservable inputs or outputs. Use dense, CPU-convertible tensors."
        )
    if len(set(d["results"])) != len(d["results"]):
        raise ValueError("Aliased result ports need an explicit output projection.")
    feeds = {name: arrays[f"{i}:0"] for i, name in enumerate(names)}
    # Only add selected intermediates to the in-memory graph. ORT infers types.
    requested = list(
        dict.fromkeys(
            v[0] for k, v in paired.items() if k in arrays and v[0] not in feeds
        )
    )
    for name in requested:
        if name not in results:
            g.output.add().name = name
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(
        proto.SerializeToString(), opts, providers=["CPUExecutionProvider"]
    )
    ort_values = dict(feeds)
    if requested:
        ort_values.update(zip(requested, sess.run(requested, feeds)))
    rows = []
    for k, (name, method, op, node) in sorted(
        paired.items(), key=lambda kv: tuple(map(int, kv[0].split(":")))
    ):
        if k not in arrays:
            continue
        a = arrays.pop(k)
        b = ort_values[name]
        metrics = measure(a, b, atol, rtol)
        i = int(k.split(":")[0])
        rows.append(
            dict(
                key=k,
                path=_path(d, d["events"][i]),
                name=name,
                method=method,
                op=op,
                node=node,
                other=summary(b, min(side, 3)),
                **metrics,
            )
        )
    first = next(
        (r["key"] for r in rows if r["status"] not in ("ok", "unsupported")), None
    )
    d["diff"] = dict(
        version=1,
        reference="PyTorch",
        candidate="ONNX Runtime " + ort.__version__,
        file=Path(onnx_path).name,
        atol=atol,
        rtol=rtol,
        first=first,
        rows=rows,
        folded=folded,
        inputs=names,
        outputs=results,
        total=sum(len(e["outputs"]) for e in d["events"]),
        onnxNodes=len(g.node),
    )
    validate(d)
    return d


def command(a):
    """A local, explicitly trusted factory can also supply its example inputs."""
    import importlib, sys
    import onnx, torch
    import json
    from . import build

    paths = [p.resolve() for p in (a.onnx, a.inputs, a.json, a.output) if p]
    if len(paths) != len(set(paths)):
        raise ValueError("Use distinct input and output files")
    mod, sep, name = a.factory.partition(":")
    if (
        not sep
        or not name.isidentifier()
        or not all(x.isidentifier() for x in mod.split("."))
    ):
        raise ValueError("Expected module:factory")
    sys.path.insert(0, str(Path.cwd()))
    try:
        setup = getattr(importlib.import_module(mod), name)()
    finally:
        sys.path.pop(0)
    args = ()
    if isinstance(setup, tuple):
        model, args = setup
    else:
        model = setup
    if not isinstance(model, torch.nn.Module):
        raise TypeError("Factory should return an nn.Module or (module, args)")
    names = a.input_names
    if a.inputs:
        g = onnx.load(str(a.onnx), load_external_data=False).graph
        init = {w.name for w in g.initializer}
        names = names or [v.name for v in g.input if v.name not in init]
        with np.load(a.inputs, allow_pickle=False) as data:
            args = tuple(torch.from_numpy(data[n]) for n in names)
    if torch.is_tensor(args):
        args = (args,)
    d = compare(
        model.eval(),
        args,
        a.onnx,
        atol=a.atol,
        rtol=a.rtol,
        input_names=names,
        output_names=a.output_names,
        limit_mib=a.limit_mib,
    )
    if a.json:
        a.json.write_text(
            json.dumps(d, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
            encoding="utf-8",
        )
    build(d, a.output)
    dx = d["diff"]
    bad = dx["first"]
    print(
        "Tensor Diff",
        sum(r["status"] != "unsupported" for r in dx["rows"]),
        "/",
        dx["total"],
        "paired · first deviation",
        bad or "none",
        "·",
        a.output,
    )
    if bad:
        r = next(r for r in dx["rows"] if r["key"] == bad)
        print(r["path"], r["node"], r["status"], r.get("maxAbs"))
    if a.fail_on_diff and (
        bad or any(r["status"] == "unsupported" for r in dx["rows"])
    ):
        raise SystemExit(1)
