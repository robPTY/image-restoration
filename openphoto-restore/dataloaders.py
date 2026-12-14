import json
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


class OpenPhotoPairs(Dataset):
    def __init__(self, split="test", shots=None, transform=None):
        if split not in ("train", "test"):
            raise ValueError("Choose train or test")
        if shots is not None and (split != "train" or shots not in (0, 10, 100, 1000, 4500)):
            raise ValueError("Choose 0, 10, 100, 1000 or 4500 shots on the training split")
        self.directory = Path(__file__).resolve().parent / "data" / split
        self.pairs = json.loads((self.directory / "pairs.json").read_text())[:shots]
        self.transform = transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        pair = self.pairs[index]
        with Image.open(self.directory / pair["damaged"]) as x, Image.open(self.directory / pair["pristine"]) as y:
            images = x.convert("RGB"), y.convert("RGB")
        return self.transform(*images) if self.transform else images
