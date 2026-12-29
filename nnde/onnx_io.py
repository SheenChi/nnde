"""Inspect ONNX topology or expose typed intermediate outputs to ONNX Runtime."""

from pathlib import Path

import numpy as np


def meta(v):
    import onnx

    if not v or not v.type.HasField("tensor_type"):
        return {"shape": ["?"], "dtype": "?", "device": "ONNX"}
    t = v.type.tensor_type
    s = (
        [
            d.dim_value if d.HasField("dim_value") else d.dim_param or "?"
            for d in t.shape.dim
        ]
        if t.HasField("shape")
        else ["?"]
    )
    return {
        "shape": s,
        "dtype": onnx.TensorProto.DataType.Name(t.elem_type),
        "device": "ONNX",
    }


def summary(x, side):
    d = {
        "observed": True,
        "shape": list(x.shape),
        "dtype": str(x.dtype),
        "device": "CPU",
    }
    if side and x.size and x.dtype.kind in "buif":
        flat = x.reshape(-1, x.shape[-1] if x.ndim else 1)
        v = flat[:side, :side]
        d["values"] = [
            [float(n) if np.isfinite(n) else str(n) for n in row] for row in v
        ]
        d["zeros"] = int((x == 0).sum())
        f = x[np.isfinite(x)]
        d["stat"] = (
            [float(f.min()), float(f.max()), float(f.mean(dtype="float64"))]
            if f.size
            else [None] * 3
        ) + [int(x.size - f.size), int(np.isnan(x).sum())]
    return d


def read(path, inputs=None, side=8):
    import onnx

    model = onnx.load(str(path), load_external_data=inputs is not None)
    warnings = []
    try:
        model = onnx.shape_inference.infer_shapes(model)
    except (ValueError, RuntimeError, onnx.shape_inference.InferenceError) as exc:
        warnings.append("Shape inference: " + str(exc)[:160])
    graph = model.graph
    info = {v.name: v for v in [*graph.input, *graph.value_info, *graph.output]}
    weights = {w.name: list(w.dims) for w in graph.initializer}
    data = {
        "version": 2,
        "name": Path(path).name,
        "sourceKind": "onnx",
        "engine": "ONNX Runtime" if inputs else "ONNX · Static",
        "events": [],
        "calls": [],
        "warnings": warnings,
        "sample": side,
    }
    values = {}
    result_names = [o.name for o in graph.output]
    constants = {o for n in graph.node if n.op_type == "Constant" for o in n.output}
    if inputs:
        import onnxruntime as ort

        with np.load(str(inputs), allow_pickle=False) as arrays:
            values.update(
                {n.name: arrays[n.name] for n in graph.input if n.name not in weights}
            )
        existing = set(result_names)
        for node in graph.node:
            for o in node.output:
                if (
                    o
                    and o not in constants
                    and o not in existing
                    and o in info
                    and info[o].type.HasField("tensor_type")
                ):
                    graph.output.append(info[o])
                    existing.add(o)
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        session = ort.InferenceSession(
            model.SerializeToString(), options, providers=["CPUExecutionProvider"]
        )
        names = [o.name for o in session.get_outputs()]
        values.update(zip(names, session.run(None, values)))
    refs = {}

    def emit(op, keys, outputs, kind, title, params=()):
        i = len(data["events"])
        e = {
            "op": op,
            "inputs": keys,
            "outputs": [],
            "call": -1,
            "src": [title, 0],
            "kind": kind,
        }
        if params:
            e["weights"] = params
        for name in outputs:
            if not name:
                continue
            x = values.get(name)
            d = (
                summary(x, side)
                if isinstance(x, np.ndarray) and name not in constants
                else meta(info.get(name))
            )
            d["name"] = name
            refs[name] = str(i) + ":" + str(len(e["outputs"]))
            e["outputs"].append(d)
        data["events"].append(e)

    for arg in graph.input:
        if arg.name not in weights:
            emit(arg.name, [], [arg.name], "input", arg.name)
    for node in graph.node:
        keys = [refs[x] for x in node.input if x in refs]
        params = [[x, weights[x]] for x in node.input if x in weights]
        emit(node.op_type, keys, node.output, "op", node.name or node.op_type, params)
        data["events"][-1].update(
            inputNames=list(node.input), outputNames=list(node.output)
        )
        for entry in getattr(node, "metadata_props", ()):
            if entry.key == "namespace":
                data["events"][-1]["scope"] = entry.value
        if (
            node.op_type in ("Loop", "If", "Scan")
            and "Control flow: top-level only" not in warnings
        ):
            warnings.append("Control flow: top-level only")
    data["results"] = [refs[n] for n in result_names if n in refs]
    return data
