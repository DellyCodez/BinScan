import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers

from prepare_data import CLASSES, image_paths

SEED = 42
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32


def load_split(root, split, shuffle=False):
    return keras.utils.image_dataset_from_directory(
        Path(root) / split, class_names=CLASSES, label_mode="int",
        color_mode="rgb", image_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        shuffle=shuffle, seed=SEED
    ).prefetch(tf.data.AUTOTUNE)


def build_model(kind):
    inputs = keras.Input(shape=(*IMAGE_SIZE, 3))
    # Keras disables these random transformations during validation and inference.
    x = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
        layers.RandomBrightness(0.1),
    ], name="augmentation")(inputs)
    backbone = None
    if kind == "cnn":
        x = layers.Rescaling(1.0 / 255)(x)
        for filters in (32, 64, 128):
            x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
            x = layers.MaxPooling2D()(x)
        x = layers.GlobalAveragePooling2D()(x)
    else:
        # MobileNetV2 expects pixel values between -1 and 1.
        x = layers.Rescaling(1.0 / 127.5, offset=-1)(x)
        backbone = keras.applications.MobileNetV2(
            input_shape=(*IMAGE_SIZE, 3), include_top=False, weights="imagenet"
        )
        backbone.trainable = False
        x = backbone(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax")(x)
    return keras.Model(inputs, outputs), backbone


class ValidationF1(keras.callbacks.Callback):
    def __init__(self, dataset):
        super().__init__()
        self.dataset = dataset

    def on_epoch_end(self, epoch, logs=None):
        actual, predicted = [], []
        for images, labels in self.dataset:
            actual.extend(labels.numpy())
            predicted.extend(np.argmax(self.model(images, training=False), axis=1))
        score = f1_score(actual, predicted, labels=range(len(CLASSES)),
                         average="macro", zero_division=0)
        logs["val_macro_f1"] = score
        print(f" - val_macro_f1: {score:.4f}")


def compile_model(model, rate):
    model.compile(optimizer=keras.optimizers.Adam(rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])


def fit_model(model, train, val, epochs, weights):
    return model.fit(train, validation_data=val, epochs=epochs,
                     class_weight=weights, callbacks=[
                         ValidationF1(val),
                         keras.callbacks.EarlyStopping(
                             monitor="val_macro_f1", mode="max", patience=3,
                             restore_best_weights=True)
                     ]).history


def save_history(history, kind):
    path = Path("results")
    path.mkdir(exist_ok=True)
    with (path / f"{kind}_history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", *history])
        writer.writeheader()
        for i in range(len(history["loss"])):
            writer.writerow({"epoch": i + 1, **{k: v[i] for k, v in history.items()}})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for key in ("accuracy", "val_accuracy", "val_macro_f1"):
        axes[0].plot(range(1, len(history[key]) + 1), history[key], label=key)
    for key in ("loss", "val_loss"):
        axes[1].plot(range(1, len(history[key]) + 1), history[key], label=key)
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path / f"{kind}_training.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--model", choices=["cnn", "mobilenet"], required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--fine-tune", type=int, default=0)
    parser.add_argument("--no-class-weights", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.fine_tune < 0 or (args.model == "cnn" and args.fine_tune):
        parser.error("Use positive epochs; fine-tuning is only for MobileNetV2.")
    keras.utils.set_random_seed(SEED)
    train = load_split(args.data, "train", shuffle=True)
    val = load_split(args.data, "val")
    labels = [i for i, name in enumerate(CLASSES)
              for _ in image_paths(Path(args.data) / "train" / name)]
    weights = None if args.no_class_weights else dict(enumerate(
        compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=labels)
    ))
    print("Class weights:", weights)
    model, backbone = build_model(args.model)
    compile_model(model, 0.001)
    history = fit_model(model, train, val, args.epochs, weights)
    Path("models").mkdir(exist_ok=True)
    checkpoint = Path("models") / f"{args.model}.keras"
    model.save(checkpoint)
    if backbone is not None and args.fine_tune:
        backbone.trainable = True
        for layer in backbone.layers[:-20]:
            layer.trainable = False
        for layer in backbone.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
        compile_model(model, 0.00001)
        fine = fit_model(model, train, val, args.fine_tune, weights)
        if max(fine["val_macro_f1"]) > max(history["val_macro_f1"]):
            model.save(checkpoint)
        for key in history:
            history[key].extend(fine[key])
    save_history(history, args.model)
    print("Saved:", checkpoint)


if __name__ == "__main__":
    main()
