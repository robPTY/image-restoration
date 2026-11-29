import csv
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class VisADataset(Dataset):
    def __init__(self, root, split="train", crop_size=None):
        if split not in ("train", "test"):
            raise ValueError("VisA's one-class split supports train and test")
        if crop_size is not None and (crop_size < 2 or crop_size % 2):
            raise ValueError("crop_size must be a positive even HR size")
        self.root = Path(root)
        self.split = split
        self.crop_size = crop_size
        with (self.root / "split_csv" / "1cls.csv").open(newline="") as file:
            self.samples = [row for row in csv.DictReader(file) if row["split"] == split]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row = self.samples[index]
        with Image.open(self.root / row["image"]) as source:
            image = source.convert("RGB")
        lr, hr, box = restoration_pair(image, self.crop_size, self.split, row["image"])
        w, h = hr.size
        if row["mask"]:
            with Image.open(self.root / row["mask"]) as mask_image:
                mask = torch.from_numpy(np.array(mask_image.convert("L").crop(box)) > 0)
        else:
            mask = torch.zeros((h, w), dtype=torch.bool)
        return {
            "lr": image_tensor(lr),
            "hr": image_tensor(hr),
            "mask": mask.unsqueeze(0),
            "category": row["object"],
            "image_path": row["image"],
            "image_label": row["label"],
        }


class DIV2KDataset(Dataset):
    def __init__(self, root, split="train", crop_size=None, patches_per_image=1):
        if split not in ("train", "valid"):
            raise ValueError("DIV2K supports train and valid")
        if crop_size is not None and (crop_size < 2 or crop_size % 2):
            raise ValueError("crop_size must be a positive even HR size")
        if patches_per_image < 1 or (patches_per_image > 1 and (split != "train" or crop_size is None)):
            raise ValueError("Multiple patches require a training crop size")
        self.patches_per_image = patches_per_image
        self.split = split
        self.crop_size = crop_size
        folder = f"DIV2K_{split}_HR"
        self.archive = Path(root) / f"{folder}.zip"
        with ZipFile(self.archive) as archive:
            self.samples = sorted(name for name in archive.namelist()
                                  if Path(name).parent == Path(folder) and name.endswith(".png"))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path = self.samples[index]
        with ZipFile(self.archive) as archive, archive.open(path) as file:
            with Image.open(file) as source:
                image = source.convert("RGB")
        if self.patches_per_image > 1:
            low, high = [], []
            for _ in range(self.patches_per_image):
                lr, hr, _ = restoration_pair(image, self.crop_size, self.split, path)
                low.append(image_tensor(lr))
                high.append(image_tensor(hr))
            return {"lr": torch.stack(low), "hr": torch.stack(high), "image_path": path}
        lr, hr, _ = restoration_pair(image, self.crop_size, self.split, path)
        return {"lr": image_tensor(lr), "hr": image_tensor(hr), "image_path": path}


def restoration_pair(image, crop_size, split, path):
    width, height = image.size
    left = top = 0
    if crop_size is None:
        w, h = width - width % 2, height - height % 2
    else:
        w = h = crop_size
        if w > min(width, height):
            raise ValueError(f"Crop exceeds image size: {path}")
        if split == "train":
            left = torch.randint(width - w + 1, ()).item()
            top = torch.randint(height - h + 1, ()).item()
        else:
            left, top = (width - w) // 2, (height - h) // 2
    box = (left, top, left + w, top + h)
    hr = image.crop(box)
    lr = hr.resize((w // 2, h // 2), Image.Resampling.BICUBIC)
    return lr, hr, box


def image_tensor(image):
    return torch.from_numpy(np.array(image)).permute(2, 0, 1).float().div_(255)
