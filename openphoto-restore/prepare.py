import argparse
import json
import random
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import pyarrow.parquet as pq
from PIL import Image
from io import BytesIO

ROOT = Path(__file__).resolve().parent / "data"
REVISION = "2f7ca9c6c918d698cb8d2d00b7edc008bdf881dc"
BASE = f"https://huggingface.co/datasets/joshuachin/openphoto-restore-dataset/resolve/{REVISION}/data"


def prepare(split, shard, *, offset=0, full=False):
    directory = ROOT / split
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / (f"{shard}.json" if full else "pairs.json")
    expected = 500 if full or split == "test" else 100
    if manifest.exists():
        pairs = json.loads(manifest.read_text())
        if len(pairs) >= expected and all(
            (directory / row[key]).is_file() for row in pairs for key in ("damaged", "pristine")
        ):
            return pairs

    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        path = Path(temp) / shard
        print(f"Downloading {shard}", flush=True)
        with urlopen(f"{BASE}/{shard}?download=true", timeout=120) as response, path.open("wb") as f:
            shutil.copyfileobj(response, f)
        parquet = pq.ParquetFile(path)
        indices = list(range(offset, offset + parquet.metadata.num_rows))
        if len(indices) != 500:
            raise ValueError(f"Expected 500 pairs in {shard}")
        if split == "train" and not full:
            indices = random.Random(42).sample(indices, 100)
        selected = set(indices)
        records = {}
        index = offset
        for batch in parquet.iter_batches(batch_size=4, columns=["damaged_image", "pristine_image"]):
            for pair in batch.to_pylist():
                if index in selected:
                    row = {"index": index}
                    for key in ("damaged", "pristine"):
                        content = pair[f"{key}_image"]["bytes"]
                        with Image.open(BytesIO(content)) as im:
                            suffix = im.format.lower()
                        name = f"{index:04d}-{key}.{suffix}"
                        (directory / name).write_bytes(content)
                        row[key] = name
                    records[index] = row
                index += 1
        parquet.close()
        pending = Path(temp) / "pairs.json"
        pairs = [records[i] for i in indices]
        pending.write_text(json.dumps(pairs, indent=2))
        pending.replace(manifest)
        print(f"Prepared {len(indices)} {split} pairs", flush=True)
        return pairs


def prepare_full_train():
    directory = ROOT / "train"
    manifest = directory / "pairs.json"
    if manifest.exists():
        pairs = json.loads(manifest.read_text())
        if len(pairs) == 4500 and all(
            (directory / row[key]).is_file() for row in pairs for key in ("damaged", "pristine")
        ):
            return
    pairs = []
    for shard in range(9):
        pairs.extend(prepare("train", f"train-{shard:05d}-of-00009.parquet",
                             offset=500 * shard, full=True))
    original = random.Random(42).sample(range(500), 100)
    selected = set(original)
    remaining = [i for i in range(4500) if i not in selected]
    random.Random(42).shuffle(remaining)
    pending = manifest.with_suffix(".tmp")
    pending.write_text(json.dumps([pairs[i] for i in original + remaining], indent=2))
    pending.replace(manifest)
    print("Prepared all 4500 training pairs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-train", action="store_true")
    if parser.parse_args().full_train:
        prepare_full_train()
    else:
        prepare("train", "train-00000-of-00009.parquet")
    prepare("test", "test-00000-of-00001.parquet")
