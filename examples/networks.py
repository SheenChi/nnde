"""Independent network fixtures. No instrumentation or custom graph declarations."""

import sys

import torch
from torch import nn


class SkipNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU())
        self.bridge = nn.Sequential(
            nn.MaxPool2d(2), nn.Conv2d(8, 8, 1), nn.Upsample(scale_factor=2)
        )
        self.out = nn.Conv2d(16, 2, 1)

    def forward(self, x):
        skip = self.down(x)
        return self.out(torch.cat([skip, self.bridge(skip)], 1))


class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(12, 12)

    def forward(self, x):
        for _ in range(5):
            x = self.layer(x)
        if x.sum() > 0:
            return torch.sigmoid(x)
        return x.relu()


def predict(which):
    if which == "conv":
        return SkipNet().eval()(torch.randn(1, 3, 16, 16))
    if which == "transformer":
        layer = nn.TransformerEncoderLayer(32, 4, 64, batch_first=True)
        return nn.TransformerEncoder(layer, 4).eval()(torch.randn(1, 12, 32))
    if which == "lstm":
        return nn.LSTM(16, 32, 2, bidirectional=True).eval()(torch.randn(16, 1, 16))[0]
    if which == "shared":
        return Shared().eval()(torch.randn(2, 12))
    raise ValueError(which)


if __name__ == "__main__":
    torch.manual_seed(3)
    print(predict(sys.argv[1]).detach().mean().item())
