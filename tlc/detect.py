import cv2
import numpy as np

from .color import color_masks, find_blobs
from .data import CLASSES
from .features import extract

# index of the lamp inside the housing, top to bottom
LAMP_POSITION = {"red": 0, "yellow": 1, "green": 2}


def housing_box(lamp, color, shape):
    """Estimate the box of the whole traffic light from the box of its lit lamp."""
    x, y, w, h = lamp
    d = max(w, h)
    cx, cy = x + w / 2, y + h / 2
    cell = 1.4 * d  # lamp + spacing
    top = cy - cell * (LAMP_POSITION[color] + 0.5)

    x1, y1 = max(0, int(cx - cell / 2 - 0.2 * d)), max(0, int(top - 0.2 * d))
    x2 = min(shape[1], int(cx + cell / 2 + 0.2 * d))
    y2 = min(shape[0], int(top + 3 * cell + 0.2 * d))
    return x1, y1, x2, y2


def is_lamp(contour, box, min_size=5, max_size=120):
    """Keep blobs that are roughly round and not too small or too big."""
    _, _, w, h = box
    if not (min_size <= max(w, h) <= max_size) or not 0.6 <= w / h <= 1.7:
        return False
    return cv2.contourArea(contour) / (w * h) > 0.5  # a full circle is ~0.78


def is_dark_housing(hsv, box, lamp):
    """The housing around the lit lamp should be darker than the lamp itself."""
    x1, y1, x2, y2 = box
    x, y, w, h = lamp
    v = hsv[:, :, 2]
    return np.median(v[y1:y2, x1:x2]) < 0.6 * v[y:y + h, x:x + w].mean()


def detect(img, model):
    """Find traffic lights in a full image. Returns a list of (box, color)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    results = []

    for color, mask in color_masks(hsv).items():
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        for lamp, contour in find_blobs(mask, min_area=12):
            if not is_lamp(contour, lamp):
                continue
            box = housing_box(lamp, color, img.shape)
            if not is_dark_housing(hsv, box, lamp):
                continue
            x1, y1, x2, y2 = box
            pred = CLASSES[model.predict([extract(img[y1:y2, x1:x2])])[0]]
            # the classifier has to agree with the threshold that proposed the box
            if pred == color:
                results.append((box, pred))
    return results


def draw(img, results):
    bgr = {"red": (0, 0, 255), "yellow": (0, 220, 255), "green": (0, 200, 0)}
    out = img.copy()
    for (x1, y1, x2, y2), color in results:
        cv2.rectangle(out, (x1, y1), (x2, y2), bgr[color], 2)
        cv2.putText(out, color, (x1, max(12, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, bgr[color], 1, cv2.LINE_AA)
    return out
