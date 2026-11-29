import argparse
import sys
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.dataloaders import DIV2KDataset
from models.cnn import CNN


def rgb_psnr(output, target):
    error = (output.clamp(0, 1) - target).square().mean(dim=(1, 2, 3))
    return -10 * error.clamp_min(1e-12).log10()


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    scores = []
    for batch in loader:
        lr = batch["lr"].to(device, non_blocking=True)
        hr = batch["hr"].to(device, non_blocking=True)
        scores.append(rgb_psnr(model(lr), hr))
    return torch.cat(scores).mean().item()


def save(state, path):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.type == "cuda"
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = cuda
    amp = cuda and torch.cuda.is_bf16_supported()

    train_data = DIV2KDataset(args.data, "train", crop_size=128, patches_per_image=4)
    valid_data = DIV2KDataset(args.data, "valid", crop_size=512)
    options = dict(num_workers=args.workers, pin_memory=cuda, persistent_workers=args.workers > 0)
    loader = DataLoader(train_data, batch_size=args.batch_size // 4, shuffle=True, **options)
    valid_loader = DataLoader(valid_data, batch_size=1, **options)

    model = CNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr / 20)
    args.output.mkdir(parents=True, exist_ok=True)
    latest = args.output / "last.pt"
    best = args.output / "best.pt"
    start, best_psnr = 0, float("-inf")
    if args.resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        best_psnr, start = state["best_psnr"], state["epoch"]
        if args.epochs != schedule.T_max:
            raise ValueError("Use the original --epochs when resuming the cosine schedule")
    elif latest.exists() or best.exists():
        raise FileExistsError("Use --resume or choose a fresh --output directory")

    print(f"Device {device}, BF16 {amp}, {len(loader)} batches/epoch", flush=True)
    for epoch in range(start, args.epochs):
        model.train()
        loss_sum = torch.zeros((), device=device)
        for batch in loader:
            lr = batch["lr"].flatten(0, 1).to(device, non_blocking=True)
            hr = batch["hr"].flatten(0, 1).to(device, non_blocking=True)
            for dim in (-1, -2):
                if torch.rand(()) < 0.5:
                    lr, hr = lr.flip((dim,)), hr.flip((dim,))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                loss = F.l1_loss(model(lr), hr)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(lr)

        psnr = validate(model, valid_loader, device)
        schedule.step()
        if psnr > best_psnr:
            best_psnr = psnr
            save({"epoch": epoch + 1, "model": model.state_dict(), "psnr": psnr}, best)
        save({"epoch": epoch + 1, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
              "schedule": schedule.state_dict(), "best_psnr": best_psnr}, latest)
        mean_loss = loss_sum.item() / (len(train_data) * 4)
        print(f"Epoch {epoch + 1}/{args.epochs}  L1 {mean_loss:.5f}  val PSNR {psnr:.3f} dB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pretrain the x2 CNN on DIV2K")
    parser.add_argument("--data", type=Path, default=Path("data/DIV2K"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/cnn"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32, help="Number of patches per optimizer step")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 4 or args.batch_size % 4:
        parser.error("--batch-size must be a positive multiple of 4")
    if args.epochs < 1 or args.lr <= 0 or args.workers < 0:
        parser.error("epochs and lr must be positive and workers must be nonnegative")
    train(args)
