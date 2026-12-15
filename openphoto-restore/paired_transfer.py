import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.metrics import structural_similarity
from torch.nn import functional as F
from torch.utils.data import DataLoader

from dataloaders import OpenPhotoPairs
from frozen_mae import resize
from scratch_transfer import BACKBONES, ScratchDetector


def rgb_pair(damaged, pristine):
    return tuple(torch.from_numpy(np.array(resize(image))).permute(2, 0, 1)
                 for image in (damaged, pristine))


class PairedRestorer(ScratchDetector):
    def __init__(self, name):
        super().__init__(name, output_channels=3)
        torch.nn.init.zeros_(self.head[-1].weight)
        torch.nn.init.zeros_(self.head[-1].bias)

    def forward(self, image):
        return image + super().forward(image)


def train(args, device):
    torch.manual_seed(42)
    model = PairedRestorer(args.model).to(device)
    data = OpenPhotoPairs("train", args.shots, transform=rgb_pair)
    if len(data) != args.shots:
        raise ValueError(f"Expected {args.shots} paired examples, got {len(data)}")
    loader = DataLoader(data, batch_size=2, shuffle=True, generator=torch.Generator().manual_seed(42))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-3)
    step = 0
    while step < args.steps:
        for damaged, pristine in loader:
            x, y = (im.to(device).float() / 255 for im in (damaged, pristine))
            loss = F.l1_loss(model(x), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
            if step % 50 == 0 or step == args.steps:
                print(f"{step}/{args.steps}: RGB L1 {loss.item():.4f}", flush=True)
            if step == args.steps:
                break
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    torch.save({"model": args.model, "shots": args.shots, "steps": step, "state": model.state_dict()}, temp)
    temp.replace(args.output)


def score_model(loader, model, device, writer, name):
    preview, errors, similarities = [], [], []
    index = 0
    for damaged, pristine in loader:
        restored = damaged
        if model is not None:
            restored = (model(damaged.to(device).float() / 255).clamp(0, 1) * 255).round().byte().cpu()
        for output, target in zip(restored.permute(0, 2, 3, 1).numpy(), pristine.permute(0, 2, 3, 1).numpy()):
            mse = np.square(output.astype(np.float32) - target).mean()
            ssim = structural_similarity(output, target, data_range=255, channel_axis=-1)
            errors.append(mse)
            similarities.append(ssim)
            writer.writerow((index, name, mse, ssim))
            if index < 3:
                preview.append((output, target))
            index += 1
    print(f"{name}: {10 * np.log10(255 ** 2 / np.mean(errors)):.2f} dB pooled RGB PSNR, "
          f"{np.mean(similarities):.4f} mean RGB SSIM ({index} images)", flush=True)
    return preview


@torch.inference_mode()
def evaluate(args, device, dataset=None):
    if dataset is None:
        dataset = OpenPhotoPairs("test", transform=rgb_pair)
    loader = DataLoader(dataset, batch_size=4)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    panels = {}
    with args.output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("test_index", "method", "rgb_mse", "rgb_ssim"))
        originals = score_model(loader, None, device, writer, "Damaged")
        panels["Damaged"] = [output for output, _ in originals]
        for path in args.checkpoints:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            name = f"{checkpoint['model']}-{checkpoint['shots']}"
            if name in panels:
                raise ValueError(f"Duplicate model condition {name}")
            model = PairedRestorer(checkpoint["model"]).to(device).eval()
            model.load_state_dict(checkpoint["state"])
            panels[name] = [output for output, _ in score_model(loader, model, device, writer, name)]
            del model
    panels["Pristine"] = [target for _, target in originals]
    fig, axes = plt.subplots(3, len(panels), figsize=(2.25 * len(panels), 6.75))
    for column, (name, images) in enumerate(panels.items()):
        axes[0, column].set_title(name)
        for ax, image in zip(axes[:, column], images):
            ax.imshow(image)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(args.figure or args.output.with_suffix(".png"), dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--model", choices=("pixels", *BACKBONES), required=True)
    fit.add_argument("--shots", type=int, choices=(10, 100, 1000, 4500), required=True)
    fit.add_argument("--steps", type=int)
    fit.add_argument("--output", type=Path, required=True)
    test = commands.add_parser("evaluate")
    test.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    test.add_argument("--figure", type=Path)
    test.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.command == "train":
        minimum_steps = args.shots // 2 if args.shots >= 1000 else 1
        if args.steps is None:
            args.steps = 2250 if args.shots >= 1000 else 200
        if args.steps < minimum_steps:
            parser.error(f"--steps must be at least {minimum_steps} for {args.shots} pairs")
        train(args, device)
    else:
        evaluate(args, device)


if __name__ == "__main__":
    main()
