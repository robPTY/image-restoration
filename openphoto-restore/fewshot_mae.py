import csv

import matplotlib.pyplot as plt
import numpy as np
import torch

from dataloaders import OpenPhotoPairs
from frozen_mae import CHECKPOINT, ROOT, FrozenMAE, normalize, reconstruct, resize, scores


def train(model, shots, device):
    model.requires_grad_(False)
    for name, param in model.named_parameters():
        if name == "mask_token" or (name.startswith("decoder_") and name != "decoder_pos_embed"):
            param.requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-5, weight_decay=0.01)
    pairs = [(normalize(resize(x)).permute(2, 0, 1)[None], normalize(resize(y)))
             for x, y in OpenPhotoPairs("train", shots)]
    rng = torch.Generator().manual_seed(42)
    for epoch in range(200 // shots):
        for index in torch.randperm(shots, generator=rng).tolist():
            image, target = pairs[index]
            order = torch.randperm(196, generator=rng).to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(image.to(device), order)
            loss = torch.nn.functional.mse_loss(prediction, target.to(device))
            loss.backward()
            optimizer.step()
        print(f"{shots}-shot: {(epoch + 1) * shots}/200 updates", flush=True)
    path = CHECKPOINT.parent / f"openphoto_mae_decoder_{shots}.pt"
    torch.save({name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad}, path)


def compare():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    test = OpenPhotoPairs("test")
    with (ROOT / "frozen_mae_test.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(test) and all(int(row["test_index"]) == i for i, row in enumerate(rows))
    fig, axes = plt.subplots(3, 5, figsize=(13, 8))
    for shots in (10, 100):
        model = FrozenMAE()
        model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["model"])
        model.to(device).eval()
        if shots == 10:
            with torch.inference_mode():
                for i in range(3):
                    x, y = map(resize, test[i])
                    for column, im in ((0, x), (1, reconstruct(model, x, i, device)), (4, y)):
                        axes[i, column].imshow(im)
        train(model, shots, device)
        with torch.inference_mode():
            for i, (x, y) in enumerate(test):
                pred = reconstruct(model, resize(x), i, device)
                psnr, ssim = scores(pred, np.asarray(resize(y).convert("L")))
                rows[i][f"shots{shots}_psnr"] = psnr
                rows[i][f"shots{shots}_ssim"] = ssim
                if i < 3:
                    axes[i, 2 if shots == 10 else 3].imshow(pred)
                if (i + 1) % 100 == 0:
                    print(f"{shots}-shot: scored {i + 1}/{len(test)}", flush=True)
    with (ROOT / "fewshot_mae_test.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for ax in axes.flat:
        ax.axis("off")
    for ax, title in zip(axes[0], ("Damaged input", "Frozen MAE", "10-shot MAE", "100-shot MAE", "Pristine target")):
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(ROOT.parent / "figures" / "openphoto_fewshot_mae.png", dpi=150)
    plt.close(fig)
    for name in ("input", "mae", "shots10", "shots100"):
        psnr = np.array([float(row[f"{name}_psnr"]) for row in rows])
        pooled = -10 * np.log10(np.mean(10 ** (-psnr / 10)))
        ssim = np.mean([float(row[f"{name}_ssim"]) for row in rows])
        print(f"{name}: pooled PSNR {pooled:.2f} dB, mean SSIM {ssim:.4f}")


if __name__ == "__main__":
    compare()
