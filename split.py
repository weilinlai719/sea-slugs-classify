# split_val.py  —— 放在 sea-slugs-classify 資料夾執行
import random, shutil
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
TRAIN, VAL = DATA / "train", DATA / "val"
EXTS = (".jpg", ".jpeg", ".png")
random.seed(0)

for cls_dir in sorted(p for p in TRAIN.iterdir() if p.is_dir()):
    out = VAL / cls_dir.name
    if out.exists() and any(out.iterdir()):
        print(f"{cls_dir.name}: 已有 val，略過")
        continue
    imgs = sorted(p for p in cls_dir.iterdir() if p.suffix.lower() in EXTS)
    n_val = max(4, round(len(imgs) * 0.2))
    out.mkdir(parents=True, exist_ok=True)
    for p in random.sample(imgs, n_val):
        shutil.move(str(p), out / p.name)
    print(f"{cls_dir.name}: train {len(imgs) - n_val} / val {n_val}")