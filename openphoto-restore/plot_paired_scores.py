import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--dinov3", action="store_true")
    args = parser.parse_args()
    extended = args.extended
    stem = "openphoto_paired_extended" if extended else "openphoto_paired"
    metrics = Path(__file__).resolve().parents[1] / "metrics"
    scores = defaultdict(dict)
    with (metrics / f"{stem}.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            scores[row["method"]][int(row["test_index"])] = (
                float(row["rgb_mse"]), float(row["rgb_ssim"])
            )
    series = (
        ("Pixels only", "pixels", "#555555", "o"),
        ("MobileNetV3", "mobile", "#0072B2", "o"),
        ("ResNet-18", "resnet", "#D55E00", "s"),
        ("CLIP ViT-B/32", "clip", "#00845F", "D"),
    )
    shots = (10, 100, 1000, 4500) if extended else (10, 100)
    if args.dinov3:
        files = ["paired-dinov3.csv"]
        if extended:
            files.append("paired-dinov3-large.csv")
        for name in files:
            with (metrics / name).open(newline="") as file:
                for row in csv.DictReader(file):
                    index = int(row["test_index"])
                    values = float(row["rgb_mse"]), float(row["rgb_ssim"])
                    if row["method"] == "Damaged":
                        if not math.isclose(values[0], scores["Damaged"][index][0], rel_tol=1e-4):
                            raise ValueError(f"Damaged image {index} differs from the baseline")
                    else:
                        scores[row["method"]][index] = values
        series += (("DINOv3", "dinov3", "#8646AA", "^"),)
        stem += "_dinov3"
    test_ids = set(scores["Damaged"])
    if test_ids != set(range(500)) or any(
        set(scores[f"{model}-{k}"]) != test_ids for _, model, _, _ in series for k in shots
    ):
        raise ValueError("Expected the same 500 test images for all conditions")

    def summarize(method):
        mse, ssim = zip(*scores[method].values())
        return 10 * math.log10(255**2 / mean(mse)), mean(ssim)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.1), layout="constrained")
    baseline = summarize("Damaged")
    for index, (ax, ylabel) in enumerate(zip(axes, ("Pooled RGB PSNR (dB)", "Mean RGB SSIM"))):
        for label, model, color, marker in series:
            values = [summarize(f"{model}-{k}")[index] for k in shots]
            ax.plot(shots, values, label=label, color=color, marker=marker, linewidth=2)
        ax.axhline(baseline[index], color="#727272", linestyle="--", label="Damaged input")
        if extended:
            ax.set_xscale("log")
        ax.set(xlabel="Training pairs", ylabel=ylabel, xticks=shots, xticklabels=shots)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e7eb")
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(handles), frameon=False)
    fig.savefig(metrics / f"{stem}_scores.png", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    main()
