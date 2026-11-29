# export_hf.py
from pathlib import Path
from datasets import load_dataset

TRAIN = Path(__file__).resolve().parent / "data" / "train"
ds = load_dataset("sasha/australian_sea_slugs")["train"]
wanted = {"atagema spongiosa", "bullina lineata", "hydatina physis", "pleurobranchus peronii"}

for i, ex in enumerate(ds):
    if ex["label"].lower() not in wanted:
        continue
    out = TRAIN / ex["label"]            # 資料夾名稱要和你現有的完全一致
    out.mkdir(parents=True, exist_ok=True)
    ex["image"].convert("RGB").save(out / f"hf_{i:05d}.jpg", quality=95)