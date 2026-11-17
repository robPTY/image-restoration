import tarfile

DATA_DIR = "data/VisA.tar"

with tarfile.open(DATA_DIR, "r") as tar:
    print(tar.getnames())
    # for member in tar.getmembers():
    #     print(f"{member.name} - {member.size} bytes")