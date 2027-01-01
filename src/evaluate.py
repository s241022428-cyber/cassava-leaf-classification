"""Evaluate trained models on the test set."""
import argparse
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

from common import CLASS_NAMES, make_dataset

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True)
parser.add_argument("--splits", default="splits")
parser.add_argument("--models", nargs="+", required=True, help=".keras model files")
parser.add_argument("--out", default="results")
args = parser.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
test_ds = make_dataset(args.data, args.splits, "test")
y_true = np.concatenate([y.numpy() for _, y in test_ds])
sample = next(iter(test_ds))[0][:1]

for file in args.models:
    name = Path(file).stem
    model = tf.keras.models.load_model(file, compile=False)
    y_pred = model.predict(test_ds).argmax(axis=1)

    print("=====", name)
    print(classification_report(y_true, y_pred, labels=range(5),
                                target_names=CLASS_NAMES, digits=4, zero_division=0))

    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=range(5),
                                            display_labels=CLASS_NAMES, cmap="Blues")
    plt.title(name)
    plt.savefig(out / f"cm_{name}.png", dpi=150, bbox_inches="tight")
    plt.close()

    infer = tf.function(lambda x: model(x, training=False))
    infer(sample)  # warm-up
    start = time.perf_counter()
    for _ in range(50):
        infer(sample).numpy()
    print("Inference: %.1f ms" % ((time.perf_counter() - start) * 20))
    print("Size: %.1f MB" % (os.path.getsize(file) / 1e6))
