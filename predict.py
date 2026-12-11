import argparse
from pathlib import Path

import numpy as np
from tensorflow import keras

from prepare_data import CLASSES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--model", choices=["cnn", "mobilenet"], default="mobilenet")
    args = parser.parse_args()
    model = keras.models.load_model(Path("models") / f"{args.model}.keras")
    image = keras.utils.load_img(args.image, color_mode="rgb",
                                 target_size=(224, 224), interpolation="bilinear")
    array = keras.utils.img_to_array(image)
    scores = model(np.expand_dims(array, 0), training=False).numpy()[0]
    index = int(np.argmax(scores))
    print(f"Suggested bin: {CLASSES[index]} ({scores[index]:.1%} model score)")
    if scores[index] < 0.6:
        print("Low model score. Check the item manually.")
    print("Check local disposal rules, especially for unfamiliar or hazardous items.")


if __name__ == "__main__":
    main()
