from pathlib import Path

import cv2
import numpy as np

CLASSES = ["red", "yellow", "green"]
IMG_W, IMG_H = 32, 64


def preprocess(img):
    """Resize a BGR crop to a fixed size and convert it to HSV."""
    img = cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2HSV)


def load_split(root, split):
    """Read root/split/<class>/* and return (images, labels, paths)."""
    images, labels, paths = [], [], []
    for label, name in enumerate(CLASSES):
        folder = Path(root) / split / name
        if not folder.is_dir():
            raise FileNotFoundError(f"{folder} not found, run download_data.py first")
        for path in sorted(folder.iterdir()):
            img = cv2.imread(str(path))
            if img is None:
                continue
            images.append(img)
            labels.append(label)
            paths.append(path)
    return images, np.array(labels), paths
