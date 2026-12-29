"""A normal project entry point with no explorer dependency."""

import sys

import numpy as np
import torch
from torch import nn


def preprocess(samples):
    x = torch.from_numpy(samples)
    return (x - x.mean(dim=1, keepdim=True)) / (x.std(dim=1, keepdim=True) + 1e-5)


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.transform = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.GELU()
        )

    def forward(self, x):
        return x + self.transform(x)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(8, 32)
        self.blocks = nn.Sequential(*(ResidualBlock(32) for _ in range(4)))

    def forward(self, x):
        return self.blocks(self.stem(x))


class Segmenter(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Linear(32, 3)

    def forward(self, x):
        return self.score(x).softmax(-1)


class Confidence(nn.Module):
    def forward(self, x):
        return x.mean(-1, keepdim=True).sigmoid()


def merge(p, confidence):
    return (p * confidence).mean(dim=1).numpy()


def normalize(scores):
    return scores / scores.sum(-1, keepdims=True)


@torch.inference_mode()
def predict(n):
    samples = np.random.default_rng(19).normal(size=(2, n, 8)).astype("float32")
    features = preprocess(samples)
    encoded = Encoder().eval()(features)
    predictions = Segmenter().eval()(encoded)
    confidence = Confidence().eval()(encoded)
    return normalize(merge(predictions, confidence))


if __name__ == "__main__":
    torch.manual_seed(7)
    print(predict(int(sys.argv[1]) if len(sys.argv) > 1 else 32))
