import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from dataloaders import OpenPhotoPairs
from encoder_transfer import load_backbone, patch_grid
from frozen_mae import ROOT


BACKBONES = {"mobile": ("MobileNetV3", 288), "resnet": ("ResNet-18", 512),
             "clip": ("CLIP", 768), "dinov3": ("DINOv3", 384)}
SIZE = 224


class ScratchPairs(Dataset):
    def __init__(self, split, shots=None):
        self.photos = OpenPhotoPairs(split, shots)
        self.test = split == "test"

    def __len__(self):
        return len(self.photos)

    def __getitem__(self, index):
        pair = self.photos.pairs[index]
        with Image.open(self.photos.directory / pair["pristine"]) as image:
            clean = np.array(image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BICUBIC))
        rng = np.random.default_rng(np.random.SeedSequence([42, int(self.test), index]))
        damaged = clean.copy()
        mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
        for _ in range(rng.integers(2, 6)):
            center = rng.uniform(30, SIZE - 30, 2)
            angle = rng.uniform(0, 2 * np.pi)
            direction = np.array([np.cos(angle), np.sin(angle)])
            normal = np.array([-direction[1], direction[0]])
            length = rng.uniform(65, 180)
            t = np.linspace(0, 1, 24)[:, None]
            curve = center + (t - 0.5) * length * direction + (np.sin(np.pi * t) * rng.uniform(-13, 13)) * normal
            curve = curve.round().astype(np.int32)
            stroke = np.zeros_like(mask)
            cv2.polylines(stroke, [curve], False, 1, int(rng.integers(1, 4)))
            pixels = stroke != 0
            alpha = rng.uniform(0.55, 1.0)
            tone = rng.choice([0, 255], p=[0.25, 0.75])
            damaged[pixels] = np.rint((1 - alpha) * damaged[pixels] + alpha * tone)
            mask |= stroke
        return (torch.from_numpy(damaged).permute(2, 0, 1).float() / 255,
                torch.from_numpy(mask[None]).float(), clean)


class ScratchDetector(nn.Module):
    def __init__(self, name, output_channels=1):
        super().__init__()
        self.name = name
        if name != "pixels":
            label, channels = BACKBONES[name]
            self.backbone, mean, std = load_backbone(label)
            self.backbone.requires_grad_(False).eval()
            self.register_buffer("mean", torch.tensor(mean)[None, :, None, None])
            self.register_buffer("std", torch.tensor(std)[None, :, None, None])
            self.project = nn.Conv2d(channels, 16, 1)
        self.head = nn.Sequential(
            nn.Conv2d(22, 24, 3, padding=1), nn.ReLU(),
            nn.Conv2d(24, 24, 3, dilation=2, padding=2), nn.ReLU(),
            nn.Conv2d(24, output_channels, 3, padding=1),
        )

    def unfreeze_last_stage(self):
        if self.name == "dinov3":
            stage = self.backbone.blocks[-1]
        elif self.name == "clip":
            stage = self.backbone.transformer.resblocks[-1]
        elif self.name == "mobile":
            stage = self.backbone[-1][-1]
        else:
            stage = self.backbone[-1]
        stage.requires_grad_(True)

    def forward(self, image):
        smooth = F.avg_pool2d(image, 5, stride=1, padding=2, count_include_pad=False)
        if self.name == "pixels":
            context = image.new_zeros(image.shape[0], 16, *image.shape[-2:])
        else:
            x = (image - self.mean) / self.std
            if self.name == "dinov3":
                features = patch_grid(self.backbone, x)
            elif self.name == "clip":
                features = self.backbone.forward_intermediates(
                    x, indices=[-1], intermediates_only=True
                )["image_intermediates"][0]
            else:
                features = self.backbone(x)
            context = F.interpolate(self.project(features), size=image.shape[-2:],
                                    mode="bilinear", align_corners=False)
        return self.head(torch.cat((image, image - smooth, context), dim=1))


def fit(args, device):
    torch.manual_seed(42)
    model = ScratchDetector(args.model).to(device)
    if args.init:
        checkpoint = torch.load(args.init, map_location="cpu", weights_only=True)
        if checkpoint["model"] != args.model or checkpoint["shots"] != args.shots or checkpoint["fine_tuned"]:
            raise ValueError("Start from the frozen-head checkpoint for the same backbone and shot count")
        model.load_state_dict(checkpoint["state"])
        model.unfreeze_last_stage()
    data = ScratchPairs("train", args.shots)
    if len(data) != args.shots:
        raise ValueError(f"Expected {args.shots} support images, got {len(data)}")
    loader = DataLoader(data, batch_size=2, shuffle=True, generator=torch.Generator().manual_seed(42))
    head_params = list(model.head.parameters())
    if args.model != "pixels":
        head_params.extend(model.project.parameters())
    groups = [{"params": head_params, "lr": 1e-3 if not args.init else 1e-4}]
    if args.init:
        groups.append({"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": 1e-5})
    optimizer = torch.optim.AdamW(groups)
    step = 0
    while step < args.steps:
        for image, mask, _ in loader:
            logits = model(image.to(device))
            target = mask.to(device)
            loss = F.binary_cross_entropy_with_logits(logits, target, pos_weight=logits.new_tensor(8.0))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
            if step == args.steps or step % 50 == 0:
                print(f"{step}/{args.steps}: loss {loss.item():.4f}", flush=True)
            if step == args.steps:
                break
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": args.model, "shots": args.shots, "fine_tuned": bool(args.init),
                "state": model.state_dict()}, args.output)


def repair(image, mask):
    return cv2.inpaint(image, np.ascontiguousarray(mask, dtype=np.uint8), 3, cv2.INPAINT_TELEA)


@torch.inference_mode()
def evaluate(args, device):
    import matplotlib.pyplot as plt

    models = {}
    for path in args.checkpoints:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = ScratchDetector(checkpoint["model"]).to(device).eval()
        model.load_state_dict(checkpoint["state"])
        name = f"{checkpoint['model']}-{checkpoint['shots']}"
        if checkpoint["fine_tuned"]:
            name += "-tuned"
        if name in models:
            raise ValueError(f"Duplicate model condition: {name}")
        models[name] = model
    names = ["Damaged", "Known mask", *models]
    counts = {name: np.zeros(5, dtype=np.float64) for name in names}
    preview, index = [], 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("test_index", "method", "inside_mse", "outside_mae", "tp", "fp", "fn"))
        for inputs, masks, clean_batch in DataLoader(ScratchPairs("test"), batch_size=4):
            predicted = {name: (model(inputs.to(device)) > 0).cpu().numpy()[:, 0]
                         for name, model in models.items()}
            images = inputs.mul(255).round().byte().permute(0, 2, 3, 1).numpy()
            for j, (image, truth, clean) in enumerate(zip(images, masks.numpy()[:, 0] > 0, clean_batch.numpy())):
                images_and_masks = {"Damaged": (image, None), "Known mask": (repair(image, truth), None)}
                for name, batch in predicted.items():
                    images_and_masks[name] = (repair(image, batch[j]), batch[j])
                for name, (output, mask) in images_and_masks.items():
                    delta = output.astype(np.float32) - clean
                    mse = np.square(delta[truth]).mean()
                    mae = np.abs(delta[~truth]).mean()
                    stats = () if mask is None else ((mask & truth).sum(), (mask & ~truth).sum(), (~mask & truth).sum())
                    writer.writerow((index, name, mse, mae, *(stats or ("", "", ""))))
                    counts[name][:2] += (mse, mae)
                    if stats:
                        counts[name][2:] += stats
                if index < 3:
                    preview.append([output for output, _ in images_and_masks.values()] + [clean])
                index += 1
    for name, (mse, mae, tp, fp, fn) in counts.items():
        detection = f", mask F1 {2 * tp / (2 * tp + fp + fn):.3f}" if name in models else ""
        print(f"{name}: scratch PSNR {10 * np.log10(255 ** 2 / (mse / index)):.2f} dB, "
              f"outside MAE {mae / index:.2f}/255{detection}")
    fig, axes = plt.subplots(3, len(names) + 1, figsize=(2.25 * (len(names) + 1), 6.75))
    for row, images in zip(axes, preview):
        for ax, image in zip(row, images):
            ax.imshow(image)
            ax.axis("off")
    for ax, name in zip(axes[0], names + ["Pristine"]):
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(args.figure or args.output.with_suffix(".png"), dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--model", choices=("pixels", *BACKBONES), required=True)
    train.add_argument("--shots", type=int, choices=(10, 100), required=True)
    train.add_argument("--steps", type=int, default=200)
    train.add_argument("--init", type=Path)
    train.add_argument("--output", type=Path, required=True)
    test = commands.add_parser("evaluate")
    test.add_argument("--checkpoints", type=Path, nargs="*")
    test.add_argument("--figure", type=Path)
    test.add_argument("--output", type=Path, required=True)
    test.set_defaults(checkpoints=[])
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.command == "train":
        if args.steps < 1 or (args.init and args.model == "pixels"):
            parser.error("Use positive steps and a visual backbone for fine-tuning")
        fit(args, device)
    else:
        evaluate(args, device)


if __name__ == "__main__":
    main()
