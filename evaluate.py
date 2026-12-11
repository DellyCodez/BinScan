import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from tensorflow import keras

from train import CLASSES, load_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--model", choices=["cnn", "mobilenet"], required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    args = parser.parse_args()
    model = keras.models.load_model(Path("models") / f"{args.model}.keras")
    dataset = load_split(args.data, args.split)
    actual, predicted = [], []
    for images, labels in dataset:
        actual.extend(labels.numpy())
        predicted.extend(np.argmax(model(images, training=False), axis=1))
    report = classification_report(actual, predicted, labels=range(len(CLASSES)),
                                   target_names=CLASSES, zero_division=0,
                                   output_dict=True)
    summary = {"model": args.model, "split": args.split,
               "accuracy": accuracy_score(actual, predicted),
               "macro_f1": report["macro avg"]["f1-score"], "report": report}
    out = Path("results")
    out.mkdir(exist_ok=True)
    prefix = out / f"{args.model}_{args.split}"
    Path(f"{prefix}_metrics.json").write_text(json.dumps(summary, indent=2))
    with open(f"{prefix}_report.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "precision", "recall", "f1", "support"])
        for name in CLASSES + ["macro avg", "weighted avg"]:
            row = report[name]
            writer.writerow([name, row["precision"], row["recall"], row["f1-score"], row["support"]])
    cm = confusion_matrix(actual, predicted, labels=range(len(CLASSES)))
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(cmap="Blues")
    plt.title(f"{args.model} - {args.split}")
    plt.tight_layout()
    plt.savefig(f"{prefix}_confusion.png")
    plt.close()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
