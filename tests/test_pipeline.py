import io
import zipfile

import numpy as np
import pytest
import torch
from sklearn.svm import SVC

from download_data import extract_images
from tests.synthetic import make_light, make_scene
from tlc.color import classify_by_threshold, color_masks, find_blobs
from tlc.data import CLASSES, preprocess
from tlc.detect import detect
from tlc.features import extract, extract_all
from train_cnn import fit, predict, to_tensor


@pytest.fixture(scope="module")
def model():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 30)
    X = extract_all([make_light(CLASSES[i], rng) for i in y])
    return SVC().fit(X, y)


@pytest.mark.parametrize("color", CLASSES)
def test_baseline(color):
    img = make_light(color, np.random.default_rng(1))
    assert CLASSES[classify_by_threshold(preprocess(img))] == color


def test_red_hue_wraps_around():
    hsv = np.full((10, 10, 3), (175, 200, 200), np.uint8)
    assert color_masks(hsv)["red"].all()


def test_blob_box():
    mask = np.zeros((50, 50), np.uint8)
    mask[10:20, 5:25] = 255
    mask[40:43, 40:43] = 255
    blobs = find_blobs(mask)
    assert [b[0] for b in blobs] == [(5, 10, 20, 10), (40, 40, 3, 3)]


def test_features_do_not_depend_on_image_size():
    rng = np.random.default_rng(2)
    small, big = make_light("red", rng, (20, 45)), make_light("red", rng, (60, 130))
    assert extract(small).shape == extract(big).shape


def test_black_image_gives_finite_features():
    assert np.isfinite(extract(np.zeros((64, 32, 3), np.uint8))).all()


def test_detect_scene(model):
    lights = [("red", 50, 60), ("yellow", 200, 100), ("green", 350, 40)]
    results = detect(make_scene(lights, np.random.default_rng(3)), model)
    assert sorted(r[1] for r in results) == ["green", "red", "yellow"]
    for (x1, y1, x2, y2), color in results:
        _, x, y = next(l for l in lights if l[0] == color)
        # box center should be close to the real center
        assert abs((x1 + x2) / 2 - (x + 12)) < 5
        assert abs((y1 + y2) / 2 - (y + 32)) < 8


def test_detect_empty_scene(model):
    assert detect(np.full((200, 300, 3), 120, np.uint8), model) == []


def test_extract_images(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("repo-master/traffic_light_images/training/red/a.jpg", b"1")
        z.writestr("repo-master/traffic_light_images/test/green/b.jpg", b"2")
        z.writestr("repo-master/README.md", b"no")
    assert extract_images(zipfile.ZipFile(buf), tmp_path) == 2
    assert (tmp_path / "training/red/a.jpg").exists()
    assert (tmp_path / "test/green/b.jpg").exists()


def test_cnn_learns_synthetic_lights():
    rng = np.random.default_rng(4)
    y = np.repeat([0, 1, 2], 30)
    X = to_tensor([make_light(CLASSES[i], rng) for i in y])
    assert X.shape == (90, 3, 64, 32)
    model = fit(X, torch.from_numpy(y), epochs=10, seed=0)
    assert (predict(model, X) == y).mean() > 0.95
