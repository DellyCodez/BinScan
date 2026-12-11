import argparse
import hashlib
import zipfile
from collections import Counter
from pathlib import Path
from PIL import Image

CLASSES = ["Compost", "Recycling", "Trash"]
SPLITS = ["train", "val", "test"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
EXPECTED = {"train": [332, 1397, 698], "val": [69, 299, 150],
            "test": [72, 298, 149]}


def image_paths(folder):
    return sorted(p for p in folder.rglob("*")
                  if p.is_file() and p.suffix.lower() in EXTENSIONS)


def check_data(root):
    hashes = set()
    for split in SPLITS:
        counts = []
        for label in CLASSES:
            folder = root / split / label
            if not folder.is_dir():
                raise FileNotFoundError(folder)
            paths = image_paths(folder)
            counts.append(len(paths))
            for path in paths:
                with Image.open(path) as image:
                    image.load()
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest in hashes:
                    raise ValueError(f"Duplicate image: {path}")
                hashes.add(digest)
        print(split, dict(zip(CLASSES, counts)))
        if counts != EXPECTED[split]:
            raise ValueError(f"Unexpected {split} counts: {counts}")
    print(f"Checked {len(hashes)} unique images.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", default="BinScan_Final_Dataset.zip")
    parser.add_argument("--data", default="data")
    args = parser.parse_args()
    root = Path(args.data)
    root.mkdir(parents=True, exist_ok=True)
    if not any((root / s).exists() for s in SPLITS):
        with zipfile.ZipFile(args.zip) as archive:
            for item in archive.infolist():
                target = (root / item.filename).resolve()
                if not target.is_relative_to(root.resolve()):
                    raise ValueError("Unsafe ZIP path")
            archive.extractall(root)
    check_data(root)


if __name__ == "__main__":
    main()
