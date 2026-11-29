import argparse
import csv
import sys
from itertools import zip_longest
from pathlib import Path
from statistics import mean

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.dataloaders import VisADataset
from scripts.evaluate import SWINIR_FILE, load_models
from scripts.train import rgb_psnr


def restore(model, lr, tile):
    height, width = lr.shape[-2:]
    if tile == 0 or max(height, width) <= tile:
        return model(lr)
    output = lr.new_empty(1, 3, 2 * height, 2 * width)
    for y in range(0, height, tile):
        for x in range(0, width, tile):
            bottom, right = min(y + tile, height), min(x + tile, width)
            # Keep context around each tile and discard its outer predictions.
            top, left = max(0, y - 32), max(0, x - 32)
            patch = lr[..., top:bottom + 32, left:right + 32]
            pred = model(patch)
            output[..., 2*y:2*bottom, 2*x:2*right] = pred[
                ..., 2*(y-top):2*(bottom-top), 2*(x-left):2*(right-left)]
    return output


@torch.inference_mode()
def evaluate(args):
    dataset = VisADataset(args.data, split="test")
    indices = [i for i, row in enumerate(dataset.samples)
               if args.category == "all" or row["object"] == args.category]
    if not indices:
        raise ValueError(f"No test images found for category {args.category}")
    if args.limit:
        defective = [i for i in indices if dataset.samples[i]["mask"]]
        normal = [i for i in indices if not dataset.samples[i]["mask"]]
        indices = [i for pair in zip_longest(defective, normal) for i in pair if i is not None][:args.limit]

    models = load_models(args.checkpoint, args.swinir, torch.device("cpu"))
    rows = []
    for n, index in enumerate(indices, 1):
        sample = dataset[index]
        lr, hr = sample["lr"][None], sample["hr"][None]
        mask = sample["mask"][0]
        pixels = int(mask.sum())
        for name, model in models.items():
            output = restore(model, lr, args.tile).clamp_(0, 1)
            mae = (output - hr).abs()[0, :, mask].mean().item() if pixels else None
            rows.append(dict(category=sample["category"], image=sample["image_path"], method=name,
                             defect_pixels=pixels, defect_mae=mae, psnr_db=rgb_psnr(output, hr).item()))
        print(f"{n}/{len(indices)}  {sample['image_path']}", flush=True)

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print("Method         PSNR (dB)   Defect MAE [0,1]   Images   With mask")
    for name in models:
        group = [r for r in rows if r["method"] == name]
        errors = [r["defect_mae"] for r in group if r["defect_pixels"]]
        masked = f"{mean(errors):.6f}" if errors else "n/a"
        print(f"{name:<14} {mean(r['psnr_db'] for r in group):>9.3f}   {masked:>16}   "
              f"{len(group):>6}   {len(errors):>9}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Full-image VisA x2 reconstruction on CPU")
    parser.add_argument("--category", default="pcb1", help="VisA category or all")
    parser.add_argument("--data", type=Path, default=ROOT / "data/VisA")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/best.pt")
    parser.add_argument("--swinir", type=Path, default=ROOT / "checkpoints" / SWINIR_FILE)
    parser.add_argument("--limit", type=int, help="Preview with alternating defective and normal images")
    parser.add_argument("--tile", type=int, default=256, help="LR tile size in pixels; 0 for untiled inference")
    parser.add_argument("--csv", type=Path, help="Write per-image, per-method scores")
    args = parser.parse_args()
    if args.tile < 0 or args.tile % 8 or (args.limit is not None and args.limit < 1):
        parser.error("tile must be a nonnegative multiple of 8 and limit must be positive")
    evaluate(args)
