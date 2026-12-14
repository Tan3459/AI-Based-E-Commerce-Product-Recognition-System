from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf

CLASS_NAMES = [
    "T-shirt_top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle_boot",
]

# Keep counts small so CPU training finishes quickly (increase later for higher accuracy)
SAMPLES_PER_CLASS = {"train": 150, "val": 30, "test": 30}


def save_split(images, labels, split_name, limit_per_class):
    counts = {i: 0 for i in range(len(CLASS_NAMES))}
    base_dir = Path("data") / split_name

    for idx, (img_arr, label) in enumerate(zip(images, labels)):
        label = int(label)
        if counts[label] >= limit_per_class:
            continue

        class_dir = base_dir / CLASS_NAMES[label]
        class_dir.mkdir(parents=True, exist_ok=True)

        # Convert 28x28 grayscale to RGB JPEG
        img = Image.fromarray(img_arr).convert("RGB")
        img.save(class_dir / f"{split_name}_{idx}.jpg", quality=95)
        counts[label] += 1


def main():
    (x_train_full, y_train_full), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

    # Split train_full into train and val
    x_train, y_train = x_train_full[:50000], y_train_full[:50000]
    x_val, y_val = x_train_full[50000:], y_train_full[50000:]

    save_split(x_train, y_train, "train", SAMPLES_PER_CLASS["train"])
    save_split(x_val, y_val, "val", SAMPLES_PER_CLASS["val"])
    save_split(x_test, y_test, "test", SAMPLES_PER_CLASS["test"])
    print("Dataset ready in data/train, data/val, and data/test.")


if __name__ == "__main__":
    main()