import sys
from pathlib import Path

import torch
from torch.nn.functional import adaptive_avg_pool2d
from torch.nn.functional import normalize
from torch.utils.data import DataLoader

from dataloaders import OpenPhotoPairs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.dinov3 import recognition


def report(name, queries, gallery):
    similarity = torch.cat(queries) @ torch.cat(gallery).T
    matches = similarity.argmax(1) == torch.arange(len(similarity))
    print(f"{name} top-1: {matches.sum()}/{len(matches)} ({matches.float().mean():.2%})")


@torch.inference_mode()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, transform = recognition(device)
    pairs = OpenPhotoPairs(transform=lambda x, y: (transform(x), transform(y)))
    queries, gallery = [], []
    pixels, originals = [], []
    for damaged, pristine in DataLoader(pairs, batch_size=8):
        images = torch.cat([damaged, pristine])
        a, b = normalize(adaptive_avg_pool2d(images, 16).flatten(1)).chunk(2)
        pixels.append(a)
        originals.append(b)
        x, y = normalize(model(images.to(device))).cpu().chunk(2)
        queries.append(x)
        gallery.append(y)
    report("16x16 pixels", pixels, originals)
    report("DINOv3", queries, gallery)


if __name__ == "__main__":
    main()
