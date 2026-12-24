"""Small CNN on the raw pixels, compared with the model saved by train.py."""
import argparse

import cv2
import joblib
import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from torch import nn

from tlc.data import CLASSES, IMG_H, IMG_W, load_split
from tlc.features import extract_all
from train import SEED, row


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers, channels = [], 3
        for out in (16, 32, 64):
            layers += [nn.Conv2d(channels, out, 3, padding=1), nn.BatchNorm2d(out),
                       nn.ReLU(), nn.MaxPool2d(2)]
            channels = out
        self.conv = nn.Sequential(*layers)
        # flatten and not global pooling, because the height of the lit lamp matters
        self.fc = nn.Sequential(nn.Flatten(), nn.Dropout(0.3),
                                nn.Linear(64 * (IMG_H // 8) * (IMG_W // 8), len(CLASSES)))

    def forward(self, x):
        return self.fc(self.conv(x))


def to_tensor(images):
    """List of BGR crops -> float tensor (N, 3, H, W) in [-0.5, 0.5]."""
    x = np.stack([cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
                  for img in images])
    return torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255 - 0.5


def augment(x):
    """Random horizontal flip and brightness. No vertical flip, it would swap red and green."""
    flip = torch.rand(len(x)) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    gain = 0.7 + 0.6 * torch.rand(len(x), 1, 1, 1)
    return ((x + 0.5) * gain).clamp(0, 1) - 0.5


def fit(X, y, epochs, seed, batch_size=32):
    torch.manual_seed(seed)
    model = SmallCNN()
    # same balancing as class_weight="balanced" in sklearn
    counts = torch.bincount(y, minlength=len(CLASSES)).float()
    loss_fn = nn.CrossEntropyLoss(weight=len(y) / (len(CLASSES) * counts))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    model.train()
    for _ in range(epochs):
        for idx in torch.randperm(len(y)).split(batch_size):
            optimizer.zero_grad()
            loss = loss_fn(model(augment(X[idx])), y[idx])
            loss.backward()
            optimizer.step()
    return model


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return model(X).argmax(1).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()

    train_imgs, y_train, _ = load_split(args.data, "training")
    test_imgs, y_test, test_paths = load_split(args.data, "test")
    X_train, X_test = to_tensor(train_imgs), to_tensor(test_imgs)
    y = torch.from_numpy(y_train).long()

    # same folds as train.py
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    cnn_cv = []
    for fold, (tr, val) in enumerate(cv.split(X_train, y_train), 1):
        model = fit(X_train[tr], y[tr], args.epochs, SEED)
        cnn_cv.append(f1_score(y_train[val], predict(model, X_train[val]), average="macro"))
        print(f"fold {fold}: macro-F1 {cnn_cv[-1]:.3f}")

    classic = joblib.load("models/model.joblib")
    classic_cv = cross_val_score(classic, extract_all(train_imgs), y_train,
                                 scoring="f1_macro", cv=cv)
    name = type(classic).__name__
    print(f"\n5-fold CV macro F1: {name} {classic_cv.mean():.3f} ± {classic_cv.std():.3f}, "
          f"CNN {np.mean(cnn_cv):.3f} ± {np.std(cnn_cv):.3f}\n")

    # the CNN result changes a bit with the random init, so test it with a few seeds
    preds = {name: classic.predict(extract_all(test_imgs))}
    for seed in range(args.seeds):
        preds[f"CNN (seed {seed})"] = predict(fit(X_train, y, args.epochs, seed), X_test)

    print("| Model | Test accuracy | Macro F1 | Red predicted as green |\n|---|---|---|---|")
    for name, pred in preds.items():
        print(row(name, y_test, pred))
    print()
    for name, pred in preds.items():
        for i in np.flatnonzero(pred != y_test):
            print(f"{name}: {CLASSES[y_test[i]]} -> {CLASSES[pred[i]]} ({test_paths[i].name})")


if __name__ == "__main__":
    main()
