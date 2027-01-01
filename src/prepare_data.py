"""Remove exact duplicates and create a stratified 70/15/15 split."""
import argparse
import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from common import SEED, image_paths

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True, help="folder with train.csv and train_images/")
parser.add_argument("--splits", default="splits")
args = parser.parse_args()

df = pd.read_csv(Path(args.data) / "train.csv")
df["path"] = df["image_id"].map(image_paths(args.data))
print("Labels:", len(df), "| Images found:", df["path"].notna().sum())

df["hash"] = df["path"].map(lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest())
before = len(df)
df = df.drop_duplicates("hash")
print("Duplicates removed:", before - len(df))

train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=SEED)
val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["label"],
                                   random_state=SEED)

out = Path(args.splits)
out.mkdir(parents=True, exist_ok=True)
for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
    part[["image_id", "label"]].to_csv(out / f"{name}.csv", index=False)
    print(name, len(part))
