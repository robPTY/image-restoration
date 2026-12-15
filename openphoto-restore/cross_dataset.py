import argparse
import json
import sys
from pathlib import Path

from PIL import Image
import torch
from torchvision.transforms.functional import to_pil_image

from paired_transfer import evaluate, rgb_pair

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.dataloaders import DIV2KDataset, VisADataset


def pairs(name):
    data = ROOT / "data"
    if name == "deraindrop":
        folder = data / name
        for rain, clean in json.loads((folder / "pairs.json").read_text())["test_a"]:
            with Image.open(folder / rain) as x, Image.open(folder / clean) as y:
                yield rgb_pair(x.convert("RGB"), y.convert("RGB"))
        return
    if name == "visa":
        dataset = VisADataset(data / "VisA", "test", crop_size=224)
    else:
        dataset = DIV2KDataset(data / "DIV2K", "valid", crop_size=224)
    for sample in dataset:
        yield rgb_pair(to_pil_image(sample["lr"]), to_pil_image(sample["hr"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["deraindrop", "div2k", "visa"],
                        choices=["deraindrop", "div2k", "visa"])
    parser.add_argument("--shots", type=int, default=1000, choices=[10, 100, 1000, 4500])
    args = parser.parse_args()
    args.checkpoints = [ROOT / "checkpoints" / f"paired-{model}-{args.shots}.pt"
                        for model in ("pixels", "dinov3")]
    for name in args.datasets:
        print(name, flush=True)
        stem = f"openphoto_{name}_{args.shots}"
        args.output = ROOT / "metrics" / f"{stem}.csv"
        args.figure = ROOT / "figures" / f"{stem}.png"
        evaluate(args, "cuda" if torch.cuda.is_available() else "cpu", list(pairs(name)))


if __name__ == "__main__":
    main()
