from pathlib import Path
import subprocess
import sys

import modal


root = Path(__file__).resolve().parents[1]
app = modal.App("image-restoration-cnn")
volume = modal.Volume.from_name("image-restoration")
image = modal.Image.debian_slim(python_version="3.12").pip_install("torch", "numpy", "Pillow")
for source in ("scripts/train.py", "models/cnn.py", "data/dataloaders.py"):
    image = image.add_local_file(root / source, "/workspace/" + source)


@app.function(image=image, gpu="A10", cpu=4, memory=8192, timeout=86400,
              volumes={"/storage": volume}, max_containers=1)
def run(epochs: int = 200, batch_size: int = 32, resume: bool = False):
    command = [
        sys.executable, "-u", "/workspace/scripts/train.py",
        "--data", "/storage/DIV2K", "--output", "/storage/checkpoints/cnn",
        "--epochs", str(epochs), "--batch-size", str(batch_size), "--workers", "4",
    ]
    if resume:
        command.append("--resume")
    try:
        subprocess.run(command, check=True)
    finally:
        volume.commit()