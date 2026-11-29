import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

from scripts.evaluate_visa import VisADataset, SWINIR_FILE, load_models, restore


@torch.inference_mode()
def plot():
    dataset = VisADataset(root / "data/VisA", split="test")
    sample = dataset[next(i for i, r in enumerate(dataset.samples)
                          if r["object"] == "pcb1" and r["mask"])]
    hr, lr, mask = sample["hr"][None], sample["lr"][None], sample["mask"][0]
    ys, xs = mask.nonzero(as_tuple=True)
    h, w = mask.shape
    side = min(h, w, max(64, int(xs.max()-xs.min()+33), int(ys.max()-ys.min()+33)))
    x = min(w-side, max(0, int(xs.max()+xs.min()-side)//2))
    y = min(h-side, max(0, int(ys.max()+ys.min()-side)//2))
    weights = root / "checkpoints"
    models = load_models(weights / "best.pt", weights / SWINIR_FILE, torch.device("cpu"))
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), layout="constrained")
    for col, (name, model) in enumerate([("Original", None), *models.items()]):
        output = hr if model is None else restore(model, lr, 256).clamp(0, 1)
        image = output[0].permute(1, 2, 0)
        top, bottom = axes[:, col]
        top.imshow(image)
        top.set_title(name)
        top.add_patch(Rectangle((x-.5, y-.5), side, side, fill=False, edgecolor="cyan", linewidth=1))
        bottom.imshow(image[y:y+side, x:x+side], interpolation="nearest")
        for ax in (top, bottom):
            ax.set_axis_off()
        if model is not None:
            error = (output-hr).abs()[0, :, mask].mean().item()
            bottom.set_title(f"Defect MAE {error:.5f}", fontsize=10)
        else:
            bottom.set_title("Reference detail", fontsize=10)
    image_id = Path(sample["image_path"]).stem
    fig.suptitle(f"VisA pcb1 / {image_id}   |   2× super-resolution")
    path = root / "figures" / f"visa_pcb1_{image_id}.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    plot()
