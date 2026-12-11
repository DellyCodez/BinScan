# BinScan

**AI-based waste classification**  
CS 450 · Fall 2026 · San Diego State University

BinScan is a machine learning project that helps people identify whether everyday waste belongs in compost, recycling, or trash. The idea is to use a picture of an item to make waste sorting easier and reduce confusion about which bin to use.

## About the project

We explored several waste image datasets and found that some contained incorrect labels, repeated images, and a limited variety of trash items. We refined our dataset selection and preprocessing approach to address these issues.

Our approach compares a basic convolutional neural network (CNN) with MobileNetV2, a lightweight pretrained model that is suitable for future mobile applications.

## Waste categories

| Compost | Recycling | Trash |
| --- | --- | --- |
| Food scraps and organic waste | Paper, cardboard, bottles and cans | Other non-recyclable waste |

These are general categories. Local disposal rules can vary by material and location.

## Dataset

The prepared dataset is based on [NEU-Bin](https://github.com/ANKIT7044/NEU-Bin) and contains 3,464 images divided into training, validation, and testing sets.

| Category | Training | Validation | Testing | Total |
| --- | ---: | ---: | ---: | ---: |
| Compost | 332 | 69 | 72 | 473 |
| Recycling | 1,397 | 299 | 298 | 1,994 |
| Trash | 698 | 150 | 149 | 997 |
| **Total** | **2,427** | **518** | **519** | **3,464** |

The prepared archive was checked for unreadable images and exact duplicates. Since recycling has more examples than the other categories, the training pipeline supports class weights.

For more information on the datasets we explored and the cleaning process, see the [dataset documentation](data/README.md) and [dataset summary](results/dataset_summary.csv).

## Method

1. Load and resize images to 224 × 224 pixels in RGB format.
2. Normalize images according to the model and apply augmentation to training images only.
3. Train a small CNN as a baseline and MobileNetV2 using transfer learning.
4. Compare validation performance and evaluate the selected settings on the held-out test set.
5. Use a saved model to classify new images.

The evaluation scripts report accuracy, precision, recall, F1-score, and confusion matrices.

## Running BinScan

Python 3.11 or 3.12 is recommended. A GPU is useful for training but is not required to run the prediction script.

### Google Colab

[Open the training and evaluation notebook](https://colab.research.google.com/github/DellyCodez/Trash/blob/main/notebooks/BinScan.ipynb)

### Local setup

```bash
git clone https://github.com/DellyCodez/Trash.git
cd Trash
python -m pip install -r requirements.txt
```

Place the prepared `BinScan_Final_Dataset.zip` archive in the repository root. See [dataset access](data/README.md) for details.

```bash
python prepare_data.py
```

### Training

```bash
python train.py --model cnn --epochs 10
python train.py --model mobilenet --epochs 10
```

Class weights are enabled by default. Use `--no-class-weights` to compare unweighted training, or `--fine-tune 5` to optionally fine-tune MobileNetV2. Internet access is needed to download the pretrained weights.

### Evaluation

Use the validation set to compare settings:

```bash
python evaluate.py --model cnn --split val
python evaluate.py --model mobilenet --split val
```

Once the model settings are fixed, evaluate using the test set:

```bash
python evaluate.py --model cnn
python evaluate.py --model mobilenet
```

### Image prediction

After training, use the saved model to classify an image:

```bash
python predict.py path/to/photo.jpg --model mobilenet
```

## Repository structure

```text
data/             Dataset information
docs/             Project documentation
models/           Model checkpoints
notebooks/        Colab notebooks
results/          Dataset analysis and model evaluation
prepare_data.py   Dataset preparation
train.py          Model training
evaluate.py       Performance evaluation
predict.py        Image classification
requirements.txt  Python dependencies
```

## Limitations

The dataset does not cover every type of waste or every lighting condition. BinScan is intended as general sorting guidance. Hazardous items and items requiring special disposal should be checked separately.

## Team

Lyvette Reyes · Karlo Tambot · Trevin Simila · Jacob Marra · Alexander Hills
