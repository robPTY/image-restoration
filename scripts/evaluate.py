import argparse
import sys
from pathlib import Path
from time import perf_counter

import torch
from spandrel import ModelLoader
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.dataloaders import DIV2KDataset
from models.cnn import CNN
from scripts.train import rgb_psnr


SWINIR_FILE = "002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth"
SWINIR_URL = f"https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/{SWINIR_FILE}"


def load_models(checkpoint, swinir_path, device):
    cnn = CNN()
    cnn.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
    if not swinir_path.exists():
        if swinir_path.name != SWINIR_FILE:
            raise FileNotFoundError(swinir_path)
        swinir_path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(SWINIR_URL, str(swinir_path))
    swinir = ModelLoader().load_from_file(swinir_path).model
    models = {
        "Bicubic": torch.nn.Upsample(scale_factor=2, mode="bicubic", align_corners=False),
        "CNN": cnn,
        "SwinIR-S x2": swinir,
    }
    for model in models.values():
        model.to(device).eval()
    return models


@torch.inference_mode()
def evaluate(data, checkpoint, swinir_path, device):
    models = load_models(checkpoint, swinir_path, device)
    loader = DataLoader(DIV2KDataset(data, "valid", crop_size=512), batch_size=1)
    scores = {name: [] for name in models}
    times = {name: [] for name in models}
    for i, batch in enumerate(loader):
        lr, hr = batch["lr"].to(device), batch["hr"].to(device)
        for name, model in models.items():
            if i == 0:
                model(lr)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = perf_counter()
            output = model(lr)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times[name].append(1000 * (perf_counter() - start))
            if output.shape != hr.shape:
                raise ValueError(f"{name} returned {output.shape}, expected {hr.shape}")
            scores[name].append(rgb_psnr(output, hr).item())
        if (i + 1) % 10 == 0:
            print(f"Evaluated {i + 1}/{len(loader)}", flush=True)
    print(f"DIV2K validation | {len(loader)} crops | {device} | batch size 1")
    print(f"{'Method':<13} {'Parameters':>12} {'RGB PSNR (dB)':>15} {'Mean ms/crop':>14}")
    for name, model in models.items():
        count = sum(p.numel() for p in model.parameters())
        print(f"{name:<13} {count:>12,} {sum(scores[name])/len(loader):>15.4f} "
              f"{sum(times[name])/len(loader):>14.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare x2 restorers on DIV2K validation")
    parser.add_argument("--data", type=Path, default=Path("data/DIV2K"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--swinir", type=Path, default=Path("checkpoints") / SWINIR_FILE)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    evaluate(args.data, args.checkpoint, args.swinir, torch.device(args.device))
