import cv2
import numpy as np

from .data import CLASSES

# OpenCV hue is 0-179. Red wraps around, so it needs two ranges.
HSV_RANGES = {
    "red": [((0, 90, 110), (10, 255, 255)), ((165, 90, 110), (179, 255, 255))],
    "yellow": [((11, 90, 130), (35, 255, 255))],
    "green": [((40, 60, 110), (95, 255, 255))],
}


def color_masks(hsv):
    """Binary mask per class, using the HSV ranges above."""
    masks = {}
    for name in CLASSES:
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for low, high in HSV_RANGES[name]:
            mask |= cv2.inRange(hsv, np.array(low, np.uint8), np.array(high, np.uint8))
        masks[name] = mask
    return masks


def find_blobs(mask, min_area=4):
    """Bounding boxes (x, y, w, h) and contours of connected regions, largest first."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    contours.sort(key=cv2.contourArea, reverse=True)
    return [(cv2.boundingRect(c), c) for c in contours]


def classify_by_threshold(hsv):
    """Baseline: the color with the most (brightness weighted) mask pixels wins."""
    v = hsv[:, :, 2].astype(np.float32)
    masks = color_masks(hsv)
    return int(np.argmax([v[masks[name] > 0].sum() for name in CLASSES]))
