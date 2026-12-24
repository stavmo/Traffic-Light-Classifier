# Traffic Light Classifier

Given a photo of a traffic light, is it red, yellow or green?

The main approach here doesn't use a neural network. OpenCV finds the bright colored areas, I turn
each image into 26 numbers, and a small scikit-learn model does the rest. On the test set it gets
296 out of 297 images right. There's also a simple detector that looks for traffic lights in a full
street photo and draws boxes around them.

I also trained a small PyTorch CNN on the raw pixels, to see if a neural network does any better.

## Getting started

```bash
pip install -r requirements.txt
python download_data.py    # downloads the images into data/
python train.py            # trains the models and saves the best one
python train_cnn.py        # optional: trains the CNN and compares it with the saved model
```

`train.py` takes about a minute and `train_cnn.py` a few minutes on a CPU. Add `--update-readme` to `train.py` if you want it to rewrite the results tables below.

Then you can try it on your own images:

```bash
python predict.py light.jpg --crop    # a photo that's already cropped to one traffic light
python predict.py street.jpg          # a full photo, result goes to out/street_detected.png
```

To run the tests, use `python -m pytest`. They run on drawn traffic lights, so you don't need to
download the dataset first.

## Project structure

```
traffic-light-classifier/
├── download_data.py        # gets the dataset
├── train.py                # trains, compares and evaluates the models
├── train_cnn.py            # small PyTorch CNN, compared with the model from train.py
├── predict.py              # runs the trained model on an image
├── requirements.txt
├── tlc/
│   ├── data.py             # loading and resizing images
│   ├── color.py            # HSV color masks, blobs, and the baseline
│   ├── features.py         # turns an image into 26 features
│   └── detect.py           # finds traffic lights in a full image
├── tests/
│   ├── synthetic.py        # draws fake traffic lights for the tests
│   └── test_pipeline.py
└── results/
    ├── confusion_matrix.png
    └── errors.png          # the test images the model got wrong
```

Running the scripts also creates `data/`, `models/` and `out/`, which are not in git.

## How it works

### Classifying a cropped light

Every image is resized to 32x64 and converted to HSV, where it's much easier to say "this pixel is
red" than in RGB. Then I extract two kinds of features:

- **Color:** how much of the image is red, yellow or green, plus a histogram of the hues. Bright,
  saturated pixels count more, so the lit lamp matters more than the gray around it.
- **Position:** how brightness changes from top to bottom, and how high up the biggest blob of each
  color is. Red is at the top and green is at the bottom, so this says a lot.

I train an SVM and a random forest on these, and pick between them using 5-fold cross-validation on
the training set. The test set is only used for the final scores.

To check that the learning is worth it, I compare both to a baseline with no training at all: count
the bright pixels of each color, and the biggest count wins.

### The CNN

Three convolution blocks (16, 32 and 64 filters) and one linear layer, about 30,000 parameters. It
gets the same 32x64 images, but in color and with no hand-made features. The loss is weighted by
class because of the rare yellow images, and I augment with horizontal flips and brightness changes.
There are no vertical flips, since those would put the red light where the green one should be.

### Finding lights in a full photo

The detector looks for round, bright blobs in one of the three colors. The color tells it which lamp
it's looking at, so it can guess where the rest of the traffic light should be. If that area is
darker than the lamp, it goes to the classifier, and the box is kept only if the classifier agrees
on the color.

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

The one mistake is a washed-out green arrow that the model thought was red:

![the misclassified image](results/errors.png)

The baseline looks decent at 94% accuracy, but it only gets 3 of the 9 yellow lights right. Yellow is
just 3% of the data, so accuracy barely notices. Macro F1 does, which is why I report both. "Red
predicted as green" has its own column because it's the most dangerous mistake to make on a real
road.

The position features do almost all the work, and adding color on top doesn't really help. They
aren't completely colorblind though, since the blob heights come from the color masks.

### SVM vs. CNN

| Model | 5-fold CV macro F1 | Test mistakes (out of 297) | Red predicted as green |
|---|---|---|---|
| SVM, 26 features | 0.998 ± 0.002 | 1 | 0 |
| CNN, 5 random seeds | 0.999 ± 0.001 | 1-2 | 0-1 (happened in 4 of 5 seeds) |

It's basically a tie. The CNN learned from raw pixels what I had to design by hand, but on a dataset
this small and easy it had no room to do better. Its red-to-green mistakes were on dim or washed-out
red lights. I kept the SVM as the main model because it does just as well, trains much faster, and
didn't make that mistake on the test set. With one or two mistakes per model, though, the difference
is too small to say that it's really safer.

## Dataset

The data is 1,484 cropped photos from MIT's self-driving car course: 904 red, 536 green and only 44
yellow. It comes already split into training (1,187) and test (297). Since yellow is so rare, the
models use balanced class weights.

The images aren't in this repo. `download_data.py` gets them from
[this copy](https://github.com/thedch/traffic-light-classifier), and they're licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

## Limitations

- There are only 9 yellow images in the test set, so a perfect yellow score doesn't prove much.
- It expects vertical lights with red on top. Horizontal ones will probably confuse it.
- I haven't measured how good the detector is, because I don't have labeled street photos. Things
  like car tail lights can fool it.
- The color ranges are fixed, so night photos and strong glare can be a problem.
