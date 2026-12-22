"""Simple drawn traffic lights, used only for testing the code."""
import cv2
import numpy as np

from tlc.data import CLASSES

LAMP_HUE = {"red": 2, "yellow": 25, "green": 75}


def make_light(color, rng, size=(32, 64), noise=8):
    w, h = size
    img = np.full((h, w, 3), rng.integers(20, 60), np.uint8)
    r = int(w * 0.33)
    for i, name in enumerate(CLASSES):
        center = (w // 2, int(h * (i + 0.5) / 3))
        if name == color:
            hue = (LAMP_HUE[name] + int(rng.integers(-3, 4))) % 180
            hsv = np.uint8([[[hue, rng.integers(170, 256), rng.integers(200, 256)]]])
            bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].tolist()
        else:
            bgr = (25, 25, 25)
        cv2.circle(img, center, r, bgr, -1)
    noisy = img + rng.normal(0, noise, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def make_scene(lights, rng, size=(480, 320)):
    """Gray background with lights pasted at the given (color, x, y)."""
    scene = np.full((size[1], size[0], 3), 150, np.uint8)
    for color, x, y in lights:
        light = make_light(color, rng, (24, 64), noise=3)
        scene[y:y + 64, x:x + 24] = light
    return scene
