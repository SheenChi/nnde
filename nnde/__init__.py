"""Neural Network Dataflow Explorer."""

import base64
import html
import json
import math
import re
from pathlib import Path

__version__ = "0.1.0"


def validate(trace):
    structure = (
        trace.get("registrationOnly") is True
        and trace.get("modules")
        and trace.get("events") == []
        and trace.get("calls") == []
        and trace.get("results") == []
        and trace.get("failure")
        and trace.get("forward", {}).get("complete") is False
    )
    if trace.get("version") != 2 or not (trace.get("events") or structure):
        raise ValueError(
            "Expected a non-empty NNDE v2 trace. Was torch executed in this process?"
        )
    # Registration IDs do not need to be in traversal order (a parent may
    # be found later while tracing a script). Reject detached cycles.
    modules = trace.get("modules", [])
    parents = [node.get("parent") for node in modules]
    if any(type(v) is not int or not -1 <= v < len(parents) for v in parents):
        raise ValueError("Invalid module parent")
    if any(
        type(v) is not int or not 0 <= v < len(parents)
        for v in trace.get("moduleReturns", ())
    ):
        raise ValueError("Invalid module return")
    visited = set()
    for i in range(len(parents)):
        path = set()
        while i != -1 and i not in visited:
            if type(i) is not int or not 0 <= i < len(parents) or i in path:
                raise ValueError("Invalid module hierarchy")
            path.add(i)
            i = parents[i]
        visited.update(path)
    meta = trace.get("forward", {})
    assumptions = meta.get("assumptions", [])
    if not isinstance(assumptions, list):
        raise ValueError("Invalid assumptions")
    consumed = 0
    predicates = 0
    known = set()
    for i, c in enumerate(trace["calls"]):
        if "module" in c and not (
            type(c["module"]) is int and -1 <= c["module"] < len(modules)
        ):
            raise ValueError("Invalid module reference")
        if not -1 <= c["parent"] < i:
            raise ValueError("Invalid call parent")
    for i, e in enumerate(trace["events"]):
        if not -1 <= e["call"] < len(trace["calls"]) or any(
            k not in known for k in e["inputs"]
        ):
            raise ValueError(f"Invalid dependency at #{i}")
        if any(
            type(j) is not int or not 0 <= j < len(e["inputs"])
            for j in e.get("storageInputs", ())
        ):
            raise ValueError("Invalid storage reference")
        if "control" in e:
            proof = e["control"]
            if not isinstance(proof, dict) or "assumption" in e:
                raise ValueError("Invalid expression evidence")
            kind = proof.get("kind")
            if kind not in ("capacity", "mask", "selection", "scalar", "transfer"):
                raise ValueError("Unknown control")
            if kind != "capacity" and not isinstance(proof.get("expression"), str):
                raise ValueError("Missing expression")
            if kind == "scalar" and (
                e["op"] != "_local_scalar_dense"
                or type(proof.get("value")) not in (bool, int)
            ):
                raise ValueError("Invalid scalar")
            if kind in ("capacity", "mask"):
                if (
                    any(type(proof.get(k)) is not int for k in ("total", "selected"))
                    or not 0 <= proof["selected"] <= proof["total"]
                ):
                    raise ValueError("Invalid mask counts")
            if kind == "capacity" and (
                e["op"] != "mul.Tensor"
                or any(
                    type(proof.get(k)) is not int for k in ("limit", "axis", "dropped")
                )
                or proof["dropped"] != proof["total"] - proof["selected"]
            ):
                raise ValueError("Invalid capacity")
        if "assumption" in e:
            if (
                type(e["assumption"]) is not int
                or e["assumption"] != consumed
                or consumed >= len(assumptions)
            ):
                raise ValueError("Invalid assumption reference")
            choice = assumptions[consumed]
            consumed += 1
            if (
                not isinstance(choice, dict)
                or type(choice.get("event")) is not int
                or choice["event"] != i
            ):
                raise ValueError("Invalid assumption event")
            if (
                choice.get("kind") == "predicate"
                and e["op"] == "_local_scalar_dense"
                and type(choice.get("value")) is bool
            ):
                predicates += 1
            elif (
                choice.get("kind") in ("topk", "argmax", "max.dim")
                and e["op"] == choice["kind"]
                and meta.get("scenario") in ("spread", "compact")
            ):
                width, k, rows, axis = (
                    choice.get(v) for v in ("width", "k", "rows", "axis")
                )
                counts = choice.get("counts")
                if (
                    not all(type(v) is int and v >= 0 for v in (width, k, rows, axis))
                    or not 0 < k <= width
                    or not isinstance(counts, list)
                    or len(counts) != width
                    or any(type(n) is not int or not 0 <= n <= rows for n in counts)
                    or sum(counts) != rows * k
                    or len(e["outputs"]) != (1 if e["op"] == "argmax" else 2)
                    or (
                        e["op"] == "topk"
                        and e["outputs"][1].get("shape", [])[axis : axis + 1] != [k]
                    )
                    or (e["op"] != "topk" and k != 1)
                    or math.prod(e["outputs"][-1]["shape"]) != rows * k
                ):
                    raise ValueError("Invalid index allocation")
            else:
                raise ValueError("Invalid assumption")
        known.update(f"{i}:{j}" for j in range(len(e["outputs"])))
    if consumed != len(assumptions) or meta.get("decisionsUsed", 0) != predicates:
        raise ValueError("Missing assumption")
    if any(k is not None and k not in known for k in trace.get("results", ())):
        raise ValueError("Unknown model result")
    if trace.get("blocked"):
        n = trace["blocked"].get("event")
        if (
            not trace["events"]
            or n != len(trace["events"]) - 1
            or trace["events"][-1]["outputs"]
        ):
            raise ValueError("Invalid failed operation")
    if trace.get("results") and (
        trace.get("failure")
        or trace.get("blocked")
        or trace.get("forward", {}).get("complete") is False
    ):
        raise ValueError("Interrupted traces cannot have model results")


def build(
    trace,
    output="flow.html",
    *,
    examples=(),
    embed=None,
    inputs=None,
    title=None,
    input_label=None,
):
    """Produce a single, self-contained viewer. No model code is needed for this step."""
    if isinstance(trace, (str, Path)):
        trace = json.loads(Path(trace).read_text(encoding="utf-8"))
    if trace is not None:
        validate(trace)
    web = Path(__file__).parent / "web"
    content = {
        n: (web / n).read_text(encoding="utf-8")
        for n in (
            "app.js",
            "debug.js",
            "gallery.js",
            "diff.js",
            "explore.js",
            "story.js",
            "locale.js",
            "canvas.js",
            "coverage.js",
            "forward.js",
            "runtime.js",
            "bundle.js",
            "hub.js",
            "hfgraph.js",
            "compute.js",
            "fflate.min.js",
            "ir.js",
            "evidence.js",
            "model.js",
            "infer.js",
            "onnx.js",
            "ui.css",
            "dagre.min.js",
            "THIRD_PARTY.txt",
        )
    }
    content["THIRD_PARTY.txt"] = html.escape(content["THIRD_PARTY.txt"])
    for asset in (
        "gallery.json.gz",
        "ort.mjs",
        "ort.wasm.gz",
        "example.onnx",
        "blocks.onnx",
    ):
        content[asset] = base64.b64encode((web / asset).read_bytes()).decode("ascii")
    content["galleryIndex"] = (
        (web / "gallery-index.json").read_text(encoding="utf-8").replace("<", "\\u003c")
    )
    content["torchDemo"] = (
        (web / "project-demo.json").read_text(encoding="utf-8").replace("<", "\\u003c")
    )
    content.update(bundle="", inputLabel="", modelBytes="", inputBytes="")
    if (
        embed is not None
        or inputs is not None
        or title is not None
        or input_label is not None
    ):
        if embed is None or inputs is None or trace is not None or examples:
            raise ValueError("An embedded viewer requires one ONNX file and one NPZ")
        model, archive = Path(embed), Path(inputs)
        if model.suffix.lower() != ".onnx" or archive.suffix.lower() != ".npz":
            raise ValueError("Expected .onnx and .npz files")
        for source, key in ((model, "modelBytes"), (archive, "inputBytes")):
            if source.resolve() == Path(output).resolve():
                raise ValueError("The viewer must not overwrite its inputs")
            content[key] = base64.b64encode(source.read_bytes()).decode("ascii")
        content["inputLabel"] = html.escape(input_label or "内置测试输入", quote=True)
        content["bundle"] = html.escape(title or model.stem, quote=True)
    records = [trace] if trace is not None else []
    for extra in examples:
        if not isinstance(extra, dict):
            extra = json.loads(Path(extra).read_text(encoding="utf-8"))
        validate(extra)
        records.append(extra)
    content["data"] = json.dumps(
        records, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    page = re.sub(
        r"@@([\w.]+)@@",
        lambda m: content[m[1]],
        (web / "index.html").read_text(encoding="utf-8"),
    )
    Path(output).write_text(page, encoding="utf-8")
    return Path(output)


def explore(model, *args, output="flow.html", trace_path=None, sample=8, **kwargs):
    """Run the given callable once, save the trace viewer, and return its actual result."""
    from .trace import capture

    result, data = capture(model, args, kwargs, side=sample)
    if trace_path:
        Path(trace_path).write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    build(data, output)
    return result
