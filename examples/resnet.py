"""An unmodified torchvision model with random weights, for structural tests only."""

import torch
from torchvision.models import resnet18


def main():
    model = resnet18(weights=None).eval()
    with torch.inference_mode():
        pixels = torch.randn(1, 3, 128, 128)
        logits = model(pixels)
        print(logits.softmax(dim=-1).topk(3).values)


if __name__ == "__main__":
    torch.manual_seed(19)
    main()
