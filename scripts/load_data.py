from pathlib import Path
import tarfile


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parents[1] / "data"
    with tarfile.open(data_dir / "VisA.tar") as archive:
        archive.extractall(data_dir / "VisA", filter="data")
    print("Extracted VisA to", data_dir / "VisA")