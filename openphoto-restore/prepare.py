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


def prepare(split, shard):
    directory = ROOT / split
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "pairs.json"
    if manifest.exists():
        pairs = json.loads(manifest.read_text())
        if all((directory / row[key]).is_file() for row in pairs for key in ("damaged", "pristine")):
            return

    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        path = Path(temp) / shard
        print(f"Downloading {shard}", flush=True)
        with urlopen(f"{BASE}/{shard}?download=true", timeout=120) as response, path.open("wb") as f:
            shutil.copyfileobj(response, f)
        parquet = pq.ParquetFile(path)
        indices = list(range(parquet.metadata.num_rows))
        if split == "train":
            indices = random.Random(42).sample(indices, 100)
        elif len(indices) != 500:
            raise ValueError("Expected 500 test pairs")
        selected = set(indices)
        records = {}
        index = 0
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
        pending.write_text(json.dumps([records[i] for i in indices], indent=2))
        pending.replace(manifest)
        print(f"Prepared {len(indices)} {split} pairs", flush=True)


if __name__ == "__main__":
    prepare("train", "train-00000-of-00009.parquet")
    prepare("test", "test-00000-of-00001.parquet")
