import os
os.environ["MPLBACKEND"] = "Agg"

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

DATA_DIR = Path("data")
MODELS_DIR = Path("models")
IMG_SIZE = (224, 224)
BATCH_SIZE = 32


def main():
    model = tf.keras.models.load_model(MODELS_DIR / "product_classifier.keras")
    with open(MODELS_DIR / "labels.json", "r", encoding="utf-8") as f:
        class_names = json.load(f)

    test_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "test",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False,
    )

    y_true = np.concatenate([y.numpy() for _, y in test_ds], axis=0)
    y_probs = model.predict(test_ds)
    y_pred = np.argmax(y_probs, axis=1)

    print("\n=== Test Set Classification Report ===")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

    cm = confusion_matrix(y_true, y_pred, normalize="true")
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title("Normalized Confusion Matrix (Test Set)")
    plt.ylabel("Actual Category")
    plt.xlabel("Predicted Category")
    plt.tight_layout()
    plt.savefig(MODELS_DIR / "confusion_matrix.png", dpi=150)
    print("Saved confusion matrix to models/confusion_matrix.png")


if __name__ == "__main__":
    main()
