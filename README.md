# Traffic Light Classifier

Classifies the state of a traffic light (red / yellow / green) with classic computer vision:
HSV color thresholding and bounding boxes in OpenCV, and a small scikit-learn model on top of
hand-made features. It can also search a full image for traffic lights and draw boxes around them.

## How it works

**Classifying a crop**
1. Resize to 32x64 and convert to HSV.
2. Extract 26 features:
   - color: how much of the image falls in each color mask, and a hue histogram weighted by S*V
   - position: vertical brightness profile, and the height of the largest blob of each color
3. Classify with an SVM or a Random Forest. The hyperparameters and the final model are chosen
   with 5-fold cross validation on the training set.

The baseline uses no learning: it picks the color with the most bright pixels in its HSV mask.

**Detecting in a full image**
1. Threshold each color and find connected blobs.
2. Keep blobs that are round enough and have a reasonable size.
3. Estimate the box of the whole traffic light from the lit lamp (red is on top, green at the
   bottom), and check that it is darker than the lamp.
4. Run the classifier on the box, and keep it only if it agrees with the color of the blob.

## Usage

```bash
pip install -r requirements.txt
python download_data.py
python train.py --update-readme

python predict.py street.jpg                 # find lights, saves out/street_detected.png
python predict.py light.jpg --crop           # classify an image that is already cropped

python -m pytest
```

## Dataset

1484 cropped traffic light images from the MIT self-driving car course (904 red, 536 green,
44 yellow), already split to about 80% training and 20% test. The images are licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) and are not included in this repo.
`download_data.py` takes them from [this copy](https://github.com/thedch/traffic-light-classifier).

The classes are very unbalanced (yellow is about 3%), so I use balanced class weights and look at
macro F1 and not only accuracy. I also count red lights predicted as green, since this is the
most dangerous mistake.

## Results

<!-- results -->
| Model | Test accuracy | Macro F1 | Red predicted as green |
|---|---|---|---|
| HSV threshold (baseline) | 0.943 | 0.800 | 0 |
| SVM (RBF) | 0.997 | 0.998 | 0 |
| Random Forest | 0.997 | 0.998 | 0 |

Feature ablation (SVM (RBF), 5-fold CV on the training set):

| Features | Macro F1 |
|---|---|
| color | 0.809 ± 0.023 |
| position | 0.998 ± 0.001 |
| all | 0.998 ± 0.002 |

Confusion matrix of the selected model (SVM (RBF)):

![confusion matrix](results/confusion_matrix.png)
<!-- /results -->

## Limitations

- There are very few yellow images, so the yellow scores are noisy.
- The detector is rule based and assumes vertical lights. It was not evaluated on a labeled
  dataset of full images, and things like car tail lights can still fool it.
- The HSV ranges are fixed, so night images or strong glare can break the thresholds.
