"""Two intentionally broken computations, using only PyTorch and synthetic inputs."""

import argparse

import torch
from torch import nn


class Projection(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Linear(3, 4)
        self.classify = nn.Linear(5, 2)

    def forward(self, x):
        features = self.encode(x).relu()
        return self.classify(features)  # Expects 5 features but receives 4.


def normalize(x):
    denominator = x - x
    ratio = x / denominator  # 0/0 gives NaN, the other entries give +/-Inf.
    return ratio.relu().mean()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=["shape", "nan"])
    args = parser.parse_args()
    torch.manual_seed(7)
    if args.case == "shape":
        Projection().eval()(torch.ones(2, 3))
    else:
        normalize(torch.tensor([1.0, 2.0, 0.0, -2.0]))
