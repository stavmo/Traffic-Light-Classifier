"""Download the MIT traffic light images (1484 crops) into data/."""
import io
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from tlc.data import CLASSES

URL = "https://github.com/thedch/traffic-light-classifier/archive/refs/heads/master.zip"
OUT = Path("data")


def extract_images(archive, out):
    count = 0
    for info in archive.infolist():
        parts = PurePosixPath(info.filename).parts
        # .../traffic_light_images/<training|test>/<color>/<file>
        if info.is_dir() or len(parts) < 4 or parts[-4] != "traffic_light_images":
            continue
        split, color, name = parts[-3:]
        if split not in ("training", "test") or color not in CLASSES:
            continue
        target = out / split / color / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read(info))
        count += 1
    return count


if __name__ == "__main__":
    print("downloading...")
    with urllib.request.urlopen(URL) as res:
        archive = zipfile.ZipFile(io.BytesIO(res.read()))
    n = extract_images(archive, OUT)
    if n == 0:
        raise SystemExit("no images found in the archive, did the source repo change?")
    print(f"saved {n} images to {OUT}/")
