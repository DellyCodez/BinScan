# BinScan

CS 450 - Fall 2026 | San Diego State University

BinScan is a waste classification project that uses image recognition to help people decide whether an item belongs in compost, recycling, or trash. Our goal is to make everyday waste sorting easier and reduce confusion about which bin to use.

## Project status

Phase 4 is in progress. The dataset is prepared and the starter training, evaluation, and prediction scripts are included. Final training results and the IEEE report still need to be completed.

## Models

- Baseline: a small convolutional neural network (CNN).
- Main model: MobileNetV2 with ImageNet transfer learning.
- Both models use 224 x 224 RGB images and the same train, validation, and test sets.
- Class weights can be used to address imbalance. Augmentation is applied only during training.

## Dataset

For Phase 4 we are starting with the cleaned NEU-Bin dataset (3,464 images). Phase 3 used a different combination of datasets; see [dataset notes](data/README.md) for the change and known limitations.

| Class | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| Compost | 332 | 69 | 72 | 473 |
| Recycling | 1397 | 299 | 298 | 1994 |
| Trash | 698 | 150 | 149 | 997 |
| Total | 2427 | 518 | 519 | 3464 |

## Getting started

Python 3.11 or 3.12 is recommended. Training in Google Colab with a GPU is recommended if you do not have one locally.

1. Clone this repository and install the dependencies:

```bash
git clone https://github.com/DellyCodez/Trash.git
cd Trash
python -m pip install -r requirements.txt
```

2. Obtain the team's `BinScan_Final_Dataset.zip` (shared in Discord). Place it in the repository root. The ZIP is not stored in GitHub because of its size and dataset redistribution requirements. Run:

```bash
python prepare_data.py
```

3. Train both models:

```bash
python train.py --model cnn --epochs 10
python train.py --model mobilenet --epochs 10
```

Both commands use class weights by default; add `--no-class-weights` for an unweighted comparison. Add `--fine-tune 5` to MobileNetV2 for an optional second stage. Review validation metrics before selecting the final model. Training outputs are saved in `results/` and model checkpoints in `models/`.

4. After deciding on the final settings, evaluate the models on the held-out test set. Do not tune on test results.

```bash
python evaluate.py --model cnn
python evaluate.py --model mobilenet
```

5. Try a picture using the selected model (example uses MobileNetV2):

```bash
python predict.py path/to/photo.jpg --model mobilenet
```

For Colab, open [the starter notebook](https://colab.research.google.com/github/DellyCodez/Trash/blob/main/notebooks/BinScan.ipynb) and follow its steps. Internet access is needed for MobileNetV2 pretrained weights.

## Repository layout

- `prepare_data.py`: extracts and checks the prepared dataset.
- `train.py`: trains the CNN or MobileNetV2.
- `evaluate.py`: exports accuracy, precision, recall, F1 and a confusion matrix.
- `predict.py`: predicts the category of one image.
- `notebooks/`: Colab instructions and earlier analysis.
- `data/`: dataset access and preparation notes.
- `models/`: saved model files (generated locally).
- `results/`: training history, evaluation tables and plots.
- `docs/`: report outline and submission checklist.

## Limitations

BinScan provides general sorting guidance, not a guarantee of local disposal rules. The dataset does not represent every type of waste. Batteries, chemicals and other special-disposal items should not be sorted using this prototype. Low-confidence or unfamiliar items should be checked manually.

## Team

Lyvette Reyes, Karlo Tambot, Trevin Simila, Jacob Marra, Alexander Hills.

See [Phase 4 tasks](docs/PHASE4.md) for the remaining work and branch plan.
