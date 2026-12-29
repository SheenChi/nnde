"""Small reproducible differential debugging example. No external files needed."""

from pathlib import Path
import argparse
import torch
from torch import nn


class Branch(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(8, 8)
        self.gate = nn.Linear(8, 8)
        self.result = nn.Linear(8, 3)

    def forward(self, x):
        v = self.project(x).relu()
        g = self.gate(x).sigmoid()
        return self.result(x + v * g)


def make():
    torch.manual_seed(193)
    return Branch().eval(), (torch.randn(1, 8),)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument(
        "--change", action="store_true", help="Add 0.25 to one branch before export"
    )
    args = parser.parse_args()
    m, x = make()
    if args.change:
        with torch.no_grad():
            m.gate.bias.add_(0.25)
    torch.onnx.export(
        m,
        x,
        args.path,
        opset_version=17,
        dynamo=False,
        input_names=["x"],
        output_names=["scores"],
    )
