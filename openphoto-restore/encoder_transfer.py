import csv
import sys

import matplotlib.pyplot as plt
import numpy as np
import open_clip
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18

from dataloaders import OpenPhotoPairs
from frozen_mae import ROOT, resize, scores

sys.path.insert(0, str(ROOT.parent))
from models.dinov3 import load_dinov3, patch_grid


def load_pairs(split):
    inputs, gray, targets = [], [], []
    for damaged, clean in OpenPhotoPairs(split, shots=100 if split == "train" else None):
        image = resize(damaged)
        inputs.append(torch.from_numpy(np.array(image)).permute(2, 0, 1))
        gray.append(torch.from_numpy(np.array(image.convert("L"))))
        targets.append(torch.from_numpy(np.array(resize(clean).convert("L"))))
    return torch.stack(inputs), torch.stack(gray), torch.stack(targets)


def cell_means(x):
    return F.avg_pool2d(x[:, None], 32).flatten(2).transpose(1, 2)


def pixel_features(gray):
    x = gray.float() / 255
    mean = cell_means(x)
    std = (cell_means(x.square()) - mean.square()).clamp_min(0).sqrt()
    return torch.cat([mean, std], dim=2)


def load_backbone(name):
    cache = ROOT.parent / "checkpoints"
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    if name == "DINOv3":
        encoder = load_dinov3()
        mean, std = encoder.pretrained_cfg["mean"], encoder.pretrained_cfg["std"]
    elif name == "MobileNetV3":
        model = timm.create_model("mobilenetv3_small_050.lamb_in1k", pretrained=True, cache_dir=str(cache / "mobilenet"))
        encoder = torch.nn.Sequential(model.conv_stem, model.bn1, model.blocks)
    elif name == "ResNet-18":
        torch.hub.set_dir(str(cache / "torchhub"))
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        encoder = torch.nn.Sequential(*list(model.children())[:-2])
    else:
        model = open_clip.create_model("ViT-B-32-quickgelu", pretrained="openai", cache_dir=str(cache / "clip"))
        encoder = model.visual
        mean, std = encoder.preprocess_cfg["mean"], encoder.preprocess_cfg["std"]
    return encoder, mean, std


def extract(name, images, device):
    encoder, mean, std = load_backbone(name)
    encoder.eval().requires_grad_(False).to(device)
    mean, std = [torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (mean, std)]
    features = []
    for batch in images.split(8):
        x = (batch.to(device).float() / 255 - mean) / std
        if name == "DINOv3":
            grid = F.avg_pool2d(patch_grid(encoder, x), 2)
        elif name == "CLIP":
            grid = encoder.forward_intermediates(x, indices=[-1], intermediates_only=True)["image_intermediates"][0]
        else:
            grid = encoder(x)
        assert grid.shape[-2:] == (7, 7)
        features.append(grid.flatten(2).transpose(1, 2).cpu())
    return torch.cat(features)


def estimate_correction(pixels, encoded, residual, shots, train_count):
    x = pixels
    if encoded is not None:
        # Learn a common 16-dimensional feature budget using support cells only.
        support = encoded[:shots].flatten(0, 1)
        centered = encoded - support.mean(0)
        cov = centered[:shots].flatten(0, 1)
        _, vectors = torch.linalg.eigh(cov.T @ cov)
        x = torch.cat([pixels, centered @ vectors[:, -16:]], dim=-1)
    support = x[:shots].flatten(0, 1)
    normalized = (x - support.mean(0)) / support.std(0).clamp_min(1e-6)
    design = normalized[:shots].flatten(0, 1)
    y = residual[:shots].flatten(0, 1)
    penalty = 0.01 * len(y) * torch.eye(design.shape[1])
    weights = torch.linalg.solve(design.T @ design + penalty, design.T @ (y - y.mean()))
    correction = normalized[train_count:] @ weights + y.mean()
    return F.interpolate(correction.reshape(-1, 1, 7, 7), size=(224, 224), mode="bilinear", align_corners=False)[:, 0]


@torch.inference_mode()
def main():
    train, x_train, y_train = load_pairs("train")
    test, x_test, y_test = load_pairs("test")
    images = torch.cat([train, test])
    pixels = pixel_features(torch.cat([x_train, x_test]))
    residual = cell_means((y_train.float() - x_train.float()) / 255)
    methods = ["Input", "Pixels only", "MobileNetV3", "ResNet-18", "CLIP", "DINOv3"]
    fig, axes = plt.subplots(2, len(methods) + 1, figsize=(16, 5))
    rows = []
    for col, name in enumerate(methods):
        encoded = None
        if col >= 2:
            encoded = extract(name, images, "cuda" if torch.cuda.is_available() else "cpu")
        for shots in ((0,) if name == "Input" else (10, 100)):
            prediction = x_test
            if shots:
                adjustment = estimate_correction(pixels, encoded, residual, shots, len(train))
                prediction = (x_test.float() + 255 * adjustment).round().clamp(0, 255).byte()
            values = []
            for i, (pred, target) in enumerate(zip(prediction.numpy(), y_test.numpy())):
                psnr, ssim = scores(Image.fromarray(pred), target)
                rows.append((i, name, shots, psnr, ssim))
                values.append((psnr, ssim))
                if i < 2 and shots in (0, 100):
                    axes[i, col].imshow(pred, cmap="gray", vmin=0, vmax=255)
            p, s = np.array(values).T
            print(f"{name} {shots}: {-10*np.log10(np.mean(10**(-p/10))):.3f} dB, SSIM {s.mean():.5f}", flush=True)
    for i in range(2):
        axes[i, -1].imshow(y_test[i], cmap="gray", vmin=0, vmax=255)
    for ax, name in zip(axes[0], methods + ["Pristine"]):
        ax.set_title(name)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(ROOT.parent / "figures" / "openphoto_encoder_transfer.png", dpi=150)
    plt.close(fig)
    with (ROOT / "encoder_transfer_scores.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("test_index", "method", "shots", "psnr", "ssim"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
