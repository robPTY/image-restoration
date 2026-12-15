import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("flowers102", "pets"), default="flowers102")
    dataset = parser.parse_args().dataset
    root = Path(__file__).resolve().parents[1]
    series = [
        ("MobileNetV3-Small", "mobilenet_scores.csv", "MobileNet", "#0072B2", "o"),
        ("ResNet-18", "resnet18_scores.csv", "ResNet", "#D55E00", "s"),
        ("CLIP ViT-B/32", "clip_scores.csv", "CLIP", "#00845F", "D"),
    ]
    dino = root / dataset / "dinov3_scores.csv"
    if dino.exists():
        series.append(("DINOv3 ViT-S/16", dino.name, "DINOv3", "#8646AA", "^"))
    if dataset == "pets":
        with (root / "pets" / "scores.csv").open(newline="") as f:
            pet_rows = list(csv.DictReader(f))
        if dino.exists():
            with dino.open(newline="") as f:
                pet_rows.extend(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(6.4, 3.9), layout="constrained")
    for label, filename, model, color, marker in series:
        scores = defaultdict(list)
        if dataset == "pets":
            for row in pet_rows:
                if row["model"] == model:
                    scores[int(row["shots"])].append(float(row["breed_accuracy"]) * 100)
        else:
            with (root / "flowers102" / filename).open(newline="") as f:
                for row in csv.DictReader(f):
                    scores[int(row["shots_per_class"])].append(float(row["top1_accuracy"]) * 100)
        shots = sorted(scores)
        ax.plot(shots, [mean(scores[k]) for k in shots], label=label, color=color,
                marker=marker, markersize=5, linewidth=2)
    ax.set(xlabel="Labeled examples per class", ylabel="Top-1 accuracy (%)",
           xticks=[0, 1, 2, 4, 8], ylim=(0, 100))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e7eb")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(root / "metrics" / f"{dataset}_shot_accuracy.png", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    main()
