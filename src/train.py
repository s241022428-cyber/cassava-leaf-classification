"""Train one of the three models: custom_cnn, mobilenetv2 or efficientnetb0."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import callbacks, layers

from common import SEED, make_dataset

# File names match the trained models used in the report
OUTPUT_NAMES = {"custom_cnn": "custom_cnn", "mobilenetv2": "mobilenetv2_v2",
                "efficientnetb0": "efficientnetb0"}


def augment(x):
    x = layers.RandomFlip("horizontal_and_vertical")(x)
    x = layers.RandomRotation(0.1)(x)
    return layers.RandomZoom(0.1)(x)


def build_custom_cnn():
    inputs = layers.Input((224, 224, 3))
    x = layers.Rescaling(1 / 255)(augment(inputs))
    for filters in [32, 64, 128, 256]:
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    return tf.keras.Model(inputs, layers.Dense(5, activation="softmax")(x))


def build_transfer(name):
    shape = (224, 224, 3)
    if name == "mobilenetv2":
        base = tf.keras.applications.MobileNetV2(input_shape=shape, include_top=False,
                                                 weights="imagenet")
        preprocess = layers.Rescaling(1 / 127.5, offset=-1)
    else:  # EfficientNet has its own preprocessing built in
        base = tf.keras.applications.EfficientNetB0(input_shape=shape, include_top=False,
                                                    weights="imagenet")
        preprocess = layers.Identity()
    inputs = layers.Input(shape)
    x = base(preprocess(augment(inputs)), training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    return tf.keras.Model(inputs, layers.Dense(5, activation="softmax")(x)), base


def compile_model(model, lr):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=OUTPUT_NAMES, required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--splits", default="splits")
    parser.add_argument("--out", default="outputs")
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = OUTPUT_NAMES[args.model]

    train_ds = make_dataset(args.data, args.splits, "train", training=True)
    val_ds = make_dataset(args.data, args.splits, "val")
    counts = pd.read_csv(Path(args.splits) / "train.csv")["label"].value_counts().sort_index()
    balanced = {i: counts.sum() / (5 * c) for i, c in counts.items()}

    checkpoint = callbacks.ModelCheckpoint(str(out / f"{name}.keras"), save_best_only=True)
    log = str(out / f"{name}_log.csv")

    if args.model == "custom_cnn":
        model = build_custom_cnn()
        compile_model(model, 1e-3)
        model.fit(train_ds, validation_data=val_ds, epochs=25, class_weight=balanced,
                  callbacks=[checkpoint, callbacks.EarlyStopping(patience=5),
                             callbacks.CSVLogger(log)])
        return

    # Transfer learning with softer (square-root) class weights
    weights = {i: float(np.sqrt(w)) for i, w in balanced.items()}
    model, base = build_transfer(args.model)

    # Phase 1: train the classifier head only
    base.trainable = False
    compile_model(model, 1e-3)
    history = model.fit(train_ds, validation_data=val_ds, epochs=5, class_weight=weights,
                        callbacks=[checkpoint, callbacks.EarlyStopping(patience=5),
                                   callbacks.CSVLogger(log)])

    # Phase 2: fine-tune the last 100 layers of the base model
    base.trainable = True
    for layer in base.layers[:-100]:
        layer.trainable = False
    compile_model(model, 1e-4)
    done = len(history.epoch)
    model.fit(train_ds, validation_data=val_ds, initial_epoch=done, epochs=done + 20,
              class_weight=weights,
              callbacks=[checkpoint, callbacks.EarlyStopping(patience=5),
                         callbacks.CSVLogger(log, append=True)])


if __name__ == "__main__":
    main()
