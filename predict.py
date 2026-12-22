import argparse
from pathlib import Path

import cv2
import joblib

from tlc.data import CLASSES
from tlc.detect import detect, draw
from tlc.features import extract


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--crop", action="store_true",
                        help="the image is already a cropped traffic light, only classify it")
    parser.add_argument("--model", default="models/model.joblib")
    parser.add_argument("--out", default="out")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"can't read {args.image}")
    model = joblib.load(args.model)

    if args.crop:
        print(CLASSES[model.predict([extract(img)])[0]])
        return

    results = detect(img, model)
    for box, color in results:
        print(f"{color} {box}")
    print(f"found {len(results)} traffic light(s)")

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    path = out / f"{Path(args.image).stem}_detected.png"
    cv2.imwrite(str(path), draw(img, results))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
