"""Create a tiny branching ONNX example and an input file. No downloads."""

import numpy as np
import onnx
from onnx import TensorProto as TP
from onnx import helper as h


def create():
    x = h.make_tensor_value_info("x", TP.FLOAT, [2, 4])
    y = h.make_tensor_value_info("scores", TP.FLOAT, [2, 4])
    nodes = [
        h.make_node("Relu", ["x"], ["positive"], name="positive"),
        h.make_node("Sigmoid", ["x"], ["gate"], name="gate"),
        h.make_node("Mul", ["positive", "gate"], ["mixed"], name="combine"),
        h.make_node("Add", ["mixed", "x"], ["scores"], name="skip"),
    ]
    model = h.make_model(
        h.make_graph(nodes, "GatedResidual", [x], [y]),
        opset_imports=[h.make_opsetid("", 17)],
        ir_version=9,
    )
    onnx.checker.check_model(model)
    onnx.save(model, "branch.onnx")
    np.savez("branch.npz", x=np.arange(-4, 4, dtype=np.float32).reshape(2, 4))


if __name__ == "__main__":
    create()
