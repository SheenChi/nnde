"""Rebuild the offline demo with python -m examples.build_demo (requires onnx, numpy)."""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def build_demo():
    rng = np.random.default_rng(42)
    nodes, weights = [], []

    def op(scope, kind, *inputs, out):
        nodes.append(helper.make_node(kind, inputs, [out], name=f"/{scope}/{kind}"))
        return out

    def project(scope, x, width, size, out):
        w = rng.normal(0, width ** -0.5, (width, size)).astype("float32")
        weights.append(numpy_helper.from_array(w, f"{scope}.weight"))
        return op(scope, "MatMul", x, weights[-1].name, out=out)

    x = project("stem", "features", 8, 16, "embedding")
    for i in range(3):
        scope = f"blocks/blocks.{i}"
        value = project(f"{scope}/value", x, 16, 32, f"value_{i}")
        value = op(f"{scope}/value", "Relu", value, out=f"active_{i}")
        gate = project(f"{scope}/gate", x, 16, 32, f"gate_{i}")
        gate = op(f"{scope}/gate", "Sigmoid", gate, out=f"scale_{i}")
        fused = op(scope, "Mul", value, gate, out=f"gated_{i}")
        output = project(f"{scope}/project", fused, 32, 16, f"update_{i}")
        x = op(scope, "Add", x, output, out=f"hidden_{i}")
    logits = project("head", x, 16, 4, "logits")
    op("head", "Softmax", logits, out="probabilities")
    graph = helper.make_graph(
        nodes, "Gated blocks",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 8])],
        [helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [1, 4])],
        weights,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    onnx.save(model, Path(__file__).resolve().parents[1] / "nnde/web/blocks.onnx")


if __name__ == "__main__":
    build_demo()
