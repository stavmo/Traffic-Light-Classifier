import numpy as np

from .color import color_masks, find_blobs
from .data import CLASSES, IMG_H, IMG_W, preprocess

HUE_BINS = 12
V_BINS = 8


def color_features(hsv):
    """Mask coverage per color + hue histogram weighted by S*V."""
    masks = color_masks(hsv)
    coverage = [np.count_nonzero(masks[c]) / masks[c].size for c in CLASSES]

    h, s, v = [hsv[:, :, i].astype(np.float32) for i in range(3)]
    # weighting makes the lit lamp count more than the gray background
    hist, _ = np.histogram(h, bins=HUE_BINS, range=(0, 180), weights=s * v)
    hist = hist / (hist.sum() + 1e-6)
    return np.concatenate([coverage, hist])


def position_features(hsv):
    """Where the lit lamp is: brightness profile + center of the largest blob."""
    v = hsv[:, :, 2].astype(np.float32)
    # ignore the sides, they are mostly background
    center = v[:, IMG_W // 4: 3 * IMG_W // 4]
    profile = np.array([part.mean() for part in np.array_split(center, V_BINS)])
    profile = (profile - profile.mean()) / (profile.std() + 1e-6)

    centers = []
    masks = color_masks(hsv)
    for name in CLASSES:
        blobs = find_blobs(masks[name])
        if blobs:
            _, y, _, h = blobs[0][0]
            centers.append((y + h / 2) / IMG_H)
        else:
            centers.append(-1)
    return np.concatenate([profile, centers])


def extract(img, kind="all"):
    hsv = preprocess(img)
    if kind == "color":
        return color_features(hsv)
    if kind == "position":
        return position_features(hsv)
    return np.concatenate([color_features(hsv), position_features(hsv)])


def extract_all(images, kind="all"):
    return np.array([extract(img, kind) for img in images])
