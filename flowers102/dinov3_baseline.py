import sys
from pathlib import Path

import torch

from resnet_baseline import embeddings, fewshot, save_scores

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.dinov3 import recognition


@torch.inference_mode()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, transform = recognition(device)
    train, labels = embeddings(model, "train", device, transform)
    test, targets = embeddings(model, "test", device, transform)
    save_scores(fewshot(train, labels, test, targets), "dinov3_scores.csv")


if __name__ == "__main__":
    main()
