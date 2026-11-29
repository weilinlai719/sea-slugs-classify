# download_seaslugs.py
import random
from pathlib import Path
from datasets import load_dataset

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

ds = load_dataset("sasha/australian_sea_slugs")
print(ds)  # 先看有哪些 split 和欄位

# 找出圖片欄位與標籤欄位
split0 = next(iter(ds.values()))
img_col = next(k for k, v in split0.features.items() if v.__class__.__name__ == "Image")
lbl_col = next(k for k, v in split0.features.items() if v.__class__.__name__ == "ClassLabel")
names = split0.features[lbl_col].names

# 如果只有 train，就自己切 train / val / test（8:1:1）
if set(ds.keys()) == {"train"}:
    tmp = ds["train"].train_test_split(test_size=0.2, seed=0, stratify_by_column=lbl_col)
    held = tmp["test"].train_test_split(test_size=0.5, seed=0, stratify_by_column=lbl_col)
    splits = {"train": tmp["train"], "val": held["train"], "test": held["test"]}
else:
    splits = {("val" if k in ("valid", "validation") else k): v for k, v in ds.items()}

for split_name, split in splits.items():
    for i, ex in enumerate(split):
        cls = names[ex[lbl_col]].replace("/", "_").strip()
        out = DATA_DIR / split_name / cls
        out.mkdir(parents=True, exist_ok=True)
        ex[img_col].convert("RGB").save(out / f"{split_name}_{i:05d}.jpg", quality=95)
    print(f"{split_name}: {len(split)} 張完成")