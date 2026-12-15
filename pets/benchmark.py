import argparse
import csv
import sys
import tarfile
import json
from io import BytesIO
from pathlib import Path

import open_clip
import numpy as np
import pyarrow.parquet as pq
import timm
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw
from timm.data import create_transform, resolve_model_data_config
from torch.nn.functional import normalize
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.dinov3 import recognition


def mask_pet(image, trimap):
    w, h = image.size
    short = min(w, h)
    side = round(0.45 * short)
    left, top = (w - short) // 2, (h - short) // 2
    labels = np.array(trimap.resize(image.size, Image.Resampling.NEAREST))
    foreground = (labels == 1) | (labels == 3)
    ys, xs = np.nonzero(foreground[top:top + short, left:left + short])
    if not len(xs):
        left, top = 0, 0
        ys, xs = np.nonzero(foreground)
        crop_w, crop_h = w, h
    else:
        crop_w = crop_h = short
    if not len(xs):
        print("Empty pet trimap: using image center", flush=True)
        xs, ys = np.array([w // 2]), np.array([h // 2])
    closest = ((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2).argmin()
    x = left + int(np.clip(xs[closest] - side // 2, 0, crop_w - side))
    y = top + int(np.clip(ys[closest] - side // 2, 0, crop_h - side))
    box = (x, y, x + side - 1, y + side - 1)
    masked = image.copy()
    ImageDraw.Draw(masked).rectangle(box, fill=(128, 128, 128))
    return masked, box


def encode(split, encoder, transform, device, trimaps=None, preview=None):
    file = hf_hub_download("timm/oxford-iiit-pet", f"data/{split}-00000-of-00001.parquet",
                           repo_type="dataset", revision="089695c834a7deb60505b7cc506672db1c31a6aa",
                           local_dir=ROOT / "data" / "pets")
    table = pq.ParquetFile(file)
    features, labels, species, occluded = [], [], [], []
    for batch in table.iter_batches(batch_size=32):
        rows = batch.to_pylist()
        images = [Image.open(BytesIO(r["image"]["bytes"])).convert("RGB") for r in rows]
        features.append(normalize(encoder(torch.stack([transform(im) for im in images]).to(device))).cpu())
        if trimaps is not None:
            batch = []
            for im, row in zip(images, rows):
                trimap = Image.open(BytesIO(trimaps[Path(row["image_id"]).stem]))
                masked, box = mask_pet(im, trimap)
                if preview is not None and len(preview) < 4:
                    preview.append((im, masked, box))
                batch.append(transform(masked))
            occluded.append(normalize(encoder(torch.stack(batch).to(device))).cpu())
        labels.extend(r["label"] for r in rows)
        species.extend(r["label_cat_dog"] for r in rows)
    meta = json.loads(table.schema_arrow.metadata[b"huggingface"])["info"]["features"]
    return (torch.cat(features), torch.tensor(labels), torch.tensor(species), meta["label"]["names"],
            torch.cat(occluded) if occluded else None)


@torch.inference_mode()
def main(trimaps=None, dinov3=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache = ROOT / "checkpoints"
    torch.hub.set_dir(str(cache / "torchhub"))
    preview = []
    filename = "masked_scores.csv" if trimaps is not None else "scores.csv"
    if dinov3:
        filename = "dinov3_" + filename
    with Path(__file__).with_name(filename).open("w", newline="") as f:
        writer = csv.writer(f)
        header = ("model", "shots", "seed", "breed_accuracy", "species_accuracy", "same_species_errors", "breed_errors")
        if trimaps is not None:
            header += ("masked_breed_accuracy", "correct_to_wrong", "wrong_to_correct")
        writer.writerow(header)
        for name in (("DINOv3",) if dinov3 else ("MobileNet", "ResNet", "CLIP")):
            if name == "DINOv3":
                encoder, transform = recognition(device)
            elif name == "MobileNet":
                m = timm.create_model("mobilenetv3_small_050.lamb_in1k", pretrained=True, cache_dir=str(cache / "mobilenet"))
                transform = create_transform(**resolve_model_data_config(m), is_training=False)
                encoder = torch.nn.Sequential(m.conv_stem, m.bn1, m.blocks, torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(1)).eval().to(device)
            elif name == "ResNet":
                encoder = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval().to(device)
                encoder.fc = torch.nn.Identity()
                transform = ResNet18_Weights.IMAGENET1K_V1.transforms()
            else:
                arch = "ViT-B-32-quickgelu"
                model, _, transform = open_clip.create_model_and_transforms(arch, pretrained="openai", device=device, cache_dir=str(cache / "clip"))
                encoder = model.eval().encode_image
            train, labels, animals, names, _ = encode("train", encoder, transform, device)
            test, targets, truth, _, masked = encode("test", encoder, transform, device, trimaps, preview)
            breed_species = torch.empty(37, dtype=torch.long)
            breed_species[labels] = animals
            assert torch.equal(breed_species[targets], truth)

            def score(weights, shots, seed):
                pred = (test @ weights.T).argmax(1)
                correct = pred == targets
                match = breed_species[pred] == truth
                values = (name, shots, seed, correct.float().mean().item(), match.float().mean().item(),
                          int((match & ~correct).sum()), int((~correct).sum()))
                if masked is not None:
                    masked_correct = (masked @ weights.T).argmax(1) == targets
                    values += (masked_correct.float().mean().item(), int((correct & ~masked_correct).sum()),
                               int((~correct & masked_correct).sum()))
                writer.writerow(values)

            if name == "CLIP":
                prompts = [f"a photo of a {breed.replace('_', ' ')} {('cat', 'dog')[animal]}."
                           for breed, animal in zip(names, breed_species)]
                score(model.encode_text(open_clip.get_tokenizer(arch)(prompts).to(device), normalize=True).cpu(), 0, "")
            for seed in range(5):
                rng = torch.Generator().manual_seed(seed)
                support = []
                for k in range(37):
                    ids = torch.where(labels == k)[0]
                    support.append(ids[torch.randperm(len(ids), generator=rng)[:8]])
                for shots in ((8,) if trimaps is not None else (1, 2, 4, 8)):
                    score(normalize(train[torch.stack(support)[:, :shots]].mean(1)), shots, seed)
            f.flush()
            print(f"{name} complete: {len(test)} test photos", flush=True)
    if preview and not dinov3:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(4, 2, figsize=(7, 10))
        for (im, masked, box), (original_ax, masked_ax) in zip(preview, axes):
            ImageDraw.Draw(im).rectangle(box, outline="red", width=4)
            original_ax.imshow(im)
            masked_ax.imshow(masked)
        for ax in axes.flat:
            ax.axis("off")
        axes[0, 0].set_title("Hole location")
        axes[0, 1].set_title("Masked input")
        fig.tight_layout()
        fig.savefig(ROOT / "figures" / "pets_foreground_masks.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--masked", action="store_true")
    parser.add_argument("--dinov3", action="store_true")
    args = parser.parse_args()
    trimaps = None
    if args.masked:
        with tarfile.open(ROOT / "data" / "pets" / "annotations.tar.gz", "r|gz") as archive:
            trimaps = {Path(entry.name).stem: archive.extractfile(entry).read()
                       for entry in archive if entry.name.startswith("annotations/trimaps/")
                       and entry.name.endswith(".png") and entry.isfile()}
    main(trimaps, args.dinov3)
