import argparse
import re
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.svm import SVC

from tlc.color import classify_by_threshold
from tlc.data import CLASSES, load_split, preprocess
from tlc.features import extract_all

SEED = 42
RESULTS = Path("results")


def get_models():
    # balanced weights because yellow is only ~3% of the data
    # no StandardScaler: the features are already on similar scales, and scaling blows up
    # hue bins that contain only noise
    svm = SVC(class_weight="balanced")
    forest = RandomForestClassifier(class_weight="balanced", random_state=SEED)
    return {
        "SVM (RBF)": (svm, {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.01, 0.1, 1]}),
        "Random Forest": (forest, {"n_estimators": [200], "max_depth": [None, 8],
                                   "min_samples_leaf": [1, 3]}),
    }


def row(name, y, pred):
    cm = confusion_matrix(y, pred, labels=range(3))
    red_as_green = cm[CLASSES.index("red"), CLASSES.index("green")]
    f1 = f1_score(y, pred, average="macro")
    return f"| {name} | {accuracy_score(y, pred):.3f} | {f1:.3f} | {red_as_green} |"


def plot_confusion(y, pred):
    ConfusionMatrixDisplay.from_predictions(y, pred, labels=range(3), display_labels=CLASSES,
                                            cmap="Blues", colorbar=False)
    plt.tight_layout()
    plt.savefig(RESULTS / "confusion_matrix.png", dpi=120)
    plt.close()


def plot_errors(images, y, pred, limit=12):
    """Save a grid with the misclassified test images."""
    wrong = np.flatnonzero(y != pred)[:limit]
    if len(wrong) == 0:
        (RESULTS / "errors.png").unlink(missing_ok=True)
        return
    fig, axes = plt.subplots(1, len(wrong), figsize=(1.4 * len(wrong) + 0.6, 2.8), squeeze=False)
    for ax, i in zip(axes[0], wrong):
        ax.imshow(cv2.cvtColor(images[i], cv2.COLOR_BGR2RGB))
        ax.set_title(f"{CLASSES[y[i]]}\n-> {CLASSES[pred[i]]}", fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(RESULTS / "errors.png", dpi=120)
    plt.close()


def update_readme(report):
    readme = Path("README.md")
    text = readme.read_text(encoding="utf-8")
    block = f"<!-- results -->\n{report}\n<!-- /results -->"
    text = re.sub(r"<!-- results -->.*<!-- /results -->", lambda _: block, text, flags=re.S)
    readme.write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--update-readme", action="store_true",
                        help="write the results table into README.md")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)

    train_imgs, y_train, _ = load_split(args.data, "training")
    test_imgs, y_test, _ = load_split(args.data, "test")
    print(f"train: {len(y_train)} {np.bincount(y_train)}, test: {len(y_test)} {np.bincount(y_test)}")

    X_train, X_test = extract_all(train_imgs), extract_all(test_imgs)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    # the final model is chosen by CV on the training set, not by test score
    fitted = {}
    for name, (model, grid) in get_models().items():
        search = GridSearchCV(model, grid, scoring="f1_macro", cv=cv, n_jobs=-1)
        fitted[name] = search.fit(X_train, y_train)
        print(f"{name}: cv macro-F1 {search.best_score_:.3f} {search.best_params_}")
    best_name = max(fitted, key=lambda n: fitted[n].best_score_)
    best = fitted[best_name].best_estimator_

    lines = ["| Model | Test accuracy | Macro F1 | Red predicted as green |", "|---|---|---|---|"]
    baseline = np.array([classify_by_threshold(preprocess(img)) for img in test_imgs])
    lines.append(row("HSV threshold (baseline)", y_test, baseline))
    for name, search in fitted.items():
        lines.append(row(name, y_test, search.predict(X_test)))

    # which features matter? same model and hyperparameters, each group alone
    lines += ["", f"Feature ablation ({best_name}, 5-fold CV on the training set):", "",
              "| Features | Macro F1 |", "|---|---|"]
    for kind in ["color", "position", "all"]:
        X = extract_all(train_imgs, kind)
        score = cross_val_score(best, X, y_train, scoring="f1_macro", cv=cv, n_jobs=-1)
        lines.append(f"| {kind} | {score.mean():.3f} ± {score.std():.3f} |")

    pred = best.predict(X_test)
    plot_confusion(y_test, pred)
    plot_errors(test_imgs, y_test, pred)
    lines += ["", f"Confusion matrix of the selected model ({best_name}):", "",
              "![confusion matrix](results/confusion_matrix.png)"]

    report = "\n".join(lines)
    print("\n" + report)
    joblib.dump(best, "models/model.joblib")
    if args.update_readme:
        update_readme(report)


if __name__ == "__main__":
    main()
