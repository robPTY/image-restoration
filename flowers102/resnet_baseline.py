import csv
from pathlib import Path

import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader
from torchvision.datasets import Flowers102
from torchvision.models import ResNet18_Weights, resnet18


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ResNet18_Weights.IMAGENET1K_V1


def embeddings(model, split, device, transform):
    dataset = Flowers102(ROOT / "data", split, transform=transform, download=True)
    features, labels = [], []
    for images, targets in DataLoader(dataset, batch_size=32):
        features.append(normalize(model(images.to(device))).cpu())
        labels.append(targets)
    print(f"Encoded {len(dataset)} {split} images", flush=True)
    return torch.cat(features), torch.cat(labels)


def fewshot(train, labels, test, targets):
    classes = torch.unique(labels)
    results = []
    for seed in range(5):
        rng = torch.Generator().manual_seed(seed)
        support = []
        for label in classes:
            indices = torch.where(labels == label)[0]
            support.append(indices[torch.randperm(len(indices), generator=rng)])
        support = torch.stack(support)
        for shots in (1, 2, 4, 8):
            prototypes = normalize(train[support[:, :shots]].mean(1))
            predictions = classes[(test @ prototypes.T).argmax(1)]
            accuracy = (predictions == targets).float().mean().item()
            results.append((seed, shots, accuracy))
    return results


def save_scores(results, filename):
    with Path(__file__).with_name(filename).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("seed", "shots_per_class", "top1_accuracy"))
        writer.writerows(results)
    for shots in (1, 2, 4, 8):
        values = torch.tensor([acc for _, k, acc in results if k == shots]) * 100
        print(f"{shots} shots: {values.mean():.2f}% (SD {values.std():.2f})")


@torch.inference_mode()
def main():
    torch.hub.set_dir(str(ROOT / "checkpoints" / "torchhub"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = resnet18(weights=WEIGHTS)
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    train, labels = embeddings(model, "train", device, WEIGHTS.transforms())
    test, targets = embeddings(model, "test", device, WEIGHTS.transforms())
    save_scores(fewshot(train, labels, test, targets), "resnet18_scores.csv")


if __name__ == "__main__":
    main()
