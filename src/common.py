"""Shared settings and data pipeline used by all three models."""
from pathlib import Path

import pandas as pd
import tensorflow as tf

SEED = 42
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
CLASS_NAMES = ["CBB", "CBSD", "CGM", "CMD", "Healthy"]


def image_paths(data_dir):
    """Map image_id to file path (images may be stored in subfolders)."""
    return {p.name: str(p) for p in (Path(data_dir) / "train_images").rglob("*.jpg")}


def load_image(path, label):
    img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    return tf.cast(img, tf.uint8), label


def make_dataset(data_dir, splits_dir, name, training=False):
    df = pd.read_csv(Path(splits_dir) / f"{name}.csv")
    paths = df["image_id"].map(image_paths(data_dir))
    ds = tf.data.Dataset.from_tensor_slices((paths.values, df["label"].values))
    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if training:
        ds = ds.shuffle(len(df))
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
