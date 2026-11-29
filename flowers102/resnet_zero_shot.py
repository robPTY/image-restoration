import csv
from pathlib import Path

import open_clip
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader
from torchvision.datasets import Flowers102
from torchvision.models import resnet18

from resnet_baseline import ROOT, WEIGHTS


@torch.inference_mode()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.hub.set_dir(str(ROOT / "checkpoints" / "torchhub"))
    resnet = resnet18(weights=WEIGHTS).eval().to(device)
    arch = "ViT-B-32-quickgelu"
    clip = open_clip.create_model(arch, pretrained="openai", device=device,
                                  cache_dir=str(ROOT / "checkpoints" / "clip")).eval()
    tokenize = open_clip.get_tokenizer(arch)

    def encode(prompts):
        tokens = tokenize(prompts)
        return torch.cat([clip.encode_text(batch.to(device), normalize=True) for batch in tokens.split(32)])

    sources = encode([f"a photo of a {name}." for name in WEIGHTS.meta["categories"]])
    flowers = encode([f"a photo of a {name}, a type of flower." for name in Flowers102.classes])
    del clip
    test = Flowers102(ROOT / "data", "test", transform=WEIGHTS.transforms())
    correct = 0
    for images, labels in DataLoader(test, batch_size=32):
        probs, indices = resnet(images.to(device)).softmax(dim=1).topk(10)
        features = normalize((sources[indices] * probs.unsqueeze(-1)).sum(1))
        predicted = (features @ flowers.T).argmax(1).cpu()
        correct += (predicted == labels).sum().item()
    with Path(__file__).with_name("resnet18_zero_shot.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("method", "correct", "total", "top1_accuracy"))
        writer.writerow(("resnet18_clip_text_conse_top10", correct, len(test), correct / len(test)))
    print(f"{correct}/{len(test)} correct ({100 * correct / len(test):.2f}%)")


if __name__ == "__main__":
    main()
