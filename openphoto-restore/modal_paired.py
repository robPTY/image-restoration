import subprocess
import sys
from pathlib import Path

import modal


ROOT = Path(__file__).resolve().parent
REMOTE = "/work/openphoto-restore"
app = modal.App("openphoto-dinov3")
data = modal.Volume.from_name("openphoto-pairs", create_if_missing=True)
results = modal.Volume.from_name("openphoto-dinov3-results", create_if_missing=True)
base = modal.Image.debian_slim(python_version="3.12")
cpu = base.pip_install("Pillow", "pyarrow").add_local_file(ROOT / "prepare.py", f"{REMOTE}/prepare.py")
gpu = (
    base.pip_install("torch==2.9.1", "torchvision==0.24.1", "timm==1.0.22",
                     "open_clip_torch==2.32.0", "opencv-python-headless", "scikit-image", "matplotlib")
    .env({"MPLBACKEND": "Agg"})
    .add_local_file(ROOT.parent / "models" / "dinov3.py", "/work/models/dinov3.py")
)
for script in ("paired_transfer", "scratch_transfer", "encoder_transfer", "frozen_mae", "dataloaders"):
    gpu = gpu.add_local_file(ROOT / f"{script}.py", f"{REMOTE}/{script}.py")


@app.function(image=cpu, volumes={f"{REMOTE}/data": data}, timeout=3600)
def prepare(large):
    subprocess.run([sys.executable, "prepare.py"] + (["--full-train"] if large else []), cwd=REMOTE, check=True)
    data.commit()


@app.function(image=gpu, gpu="L4", volumes={f"{REMOTE}/data": data, "/out": results}, timeout=14400)
def benchmark(counts, stem):
    data.reload()
    command = [sys.executable, "-u", "paired_transfer.py"]
    checkpoints = []
    for shots in counts:
        path = f"/out/checkpoints/paired-dinov3-{shots}.pt"
        checkpoints.append(path)
        if Path(path).exists():
            print(f"Reusing {path}")
            continue
        subprocess.run(command + ["train", "--model", "dinov3", "--shots", shots, "--output", path],
                       cwd=REMOTE, check=True)
        results.commit()
    subprocess.run(command + ["evaluate", "--checkpoints", *checkpoints,
                              "--output", f"/out/{stem}.csv",
                              "--figure", f"/out/{stem}.png"], cwd=REMOTE, check=True)
    results.commit()


@app.local_entrypoint()
def main(download_only: bool = False, large: bool = False):
    counts = ("1000", "4500") if large else ("10", "100")
    stem = "metrics/paired-dinov3-large" if large else "metrics/paired-dinov3"
    if not download_only:
        prepare.remote(large)
        benchmark.remote(counts, stem)
    files = [f"{stem}.csv", f"{stem}.png"]
    files.extend(f"checkpoints/paired-dinov3-{n}.pt" for n in counts)
    for name in files:
        path = ROOT.parent / name
        path.parent.mkdir(exist_ok=True)
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as f:
            for chunk in results.read_file(name):
                f.write(chunk)
        temp.replace(path)
        print(path)
