import csv
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from timm.models.vision_transformer import Block, PatchEmbed
from torch import nn

from dataloaders import OpenPhotoPairs

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT.parent / "checkpoints" / "mae_visualize_vit_base.pth"
MEAN = torch.tensor([0.485, 0.456, 0.406])
STD = torch.tensor([0.229, 0.224, 0.225])


class FrozenMAE(nn.Module):
    def __init__(self):
        super().__init__()
        norm = partial(nn.LayerNorm, eps=1e-6)
        self.patch_embed = PatchEmbed(224, 16, 3, 768)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 768))
        self.pos_embed = nn.Parameter(torch.zeros(1, 197, 768))
        self.blocks = nn.Sequential(*(Block(768, 12, qkv_bias=True, norm_layer=norm) for _ in range(12)))
        self.norm = norm(768)
        self.decoder_embed = nn.Linear(768, 512)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 512))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, 197, 512))
        self.decoder_blocks = nn.Sequential(*(Block(512, 16, qkv_bias=True, norm_layer=norm) for _ in range(8)))
        self.decoder_norm = norm(512)
        self.decoder_pred = nn.Linear(512, 16 * 16 * 3)

    def forward(self, image, order):
        tokens = self.patch_embed(image) + self.pos_embed[:, 1:]
        patches = image.new_empty(1, 196, 16 * 16 * 3)
        for visible, hidden in (order.chunk(2), order.flip(0).chunk(2)):
            cls = self.cls_token + self.pos_embed[:, :1]
            encoded = self.norm(self.blocks(torch.cat([cls, tokens[:, visible]], dim=1)))
            decoded = self.decoder_embed(encoded)
            slots = self.mask_token.expand(1, 196, -1).clone()
            slots[:, visible] = decoded[:, 1:]
            sequence = torch.cat([decoded[:, :1], slots], dim=1) + self.decoder_pos_embed
            features = self.decoder_norm(self.decoder_blocks(sequence))
            patches[:, hidden] = self.decoder_pred(features[:, 1:][:, hidden])
        return patches.reshape(14, 14, 16, 16, 3).permute(0, 2, 1, 3, 4).reshape(224, 224, 3)


def resize(image):
    return image.resize((224, 224), Image.Resampling.BICUBIC)


def normalize(image):
    return (torch.from_numpy(np.array(image)).float() / 255 - MEAN) / STD


def reconstruct(model, damaged, index, device):
    image = normalize(damaged).permute(2, 0, 1).unsqueeze(0).to(device)
    order = torch.randperm(196, generator=torch.Generator().manual_seed(42 + index)).to(device)
    prediction = (model(image, order).cpu() * STD + MEAN).clamp(0, 1)
    return Image.fromarray((prediction * 255).round().byte().numpy())


def scores(image, target):
    gray = np.asarray(image.convert("L"))
    return (peak_signal_noise_ratio(target, gray, data_range=255),
            structural_similarity(target, gray, data_range=255))


@torch.inference_mode()
def evaluate():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = FrozenMAE()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["model"])
    model.requires_grad_(False).eval().to(device)
    test = OpenPhotoPairs("test")
    rows = []
    fig, axes = plt.subplots(3, 3, figsize=(8, 8))
    for index, (damaged, target) in enumerate(test):
        damaged, target = resize(damaged), resize(target)
        restored = reconstruct(model, damaged, index, device)
        reference = np.asarray(target.convert("L"))
        rows.append((index, *scores(damaged, reference), *scores(restored, reference)))
        if index < 3:
            for ax, im in zip(axes[index], (damaged, restored, target)):
                ax.imshow(im)
                ax.axis("off")
        if (index + 1) % 50 == 0:
            print(f"{index + 1}/{len(test)}", flush=True)
    for ax, label in zip(axes[0], ("Damaged input", "Frozen MAE", "Pristine target")):
        ax.set_title(label)
    figures = ROOT.parent / "figures"
    figures.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(figures / "openphoto_frozen_mae.png", dpi=150)
    plt.close(fig)
    with (ROOT / "frozen_mae_test.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("test_index", "input_psnr", "input_ssim", "mae_psnr", "mae_ssim"))
        writer.writerows(rows)
    values = np.array(rows)
    for name, column in (("Input", 1), ("Frozen MAE", 3)):
        relative_mse = 10 ** (-values[:, column] / 10)
        pooled_psnr = -10 * np.log10(relative_mse.mean())
        print(f"{name}: pooled PSNR {pooled_psnr:.2f} dB, mean SSIM {values[:, column + 1].mean():.4f}")


if __name__ == "__main__":
    evaluate()
