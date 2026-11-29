# resplit_val.py —— 放在 sea-slugs-classify 資料夾執行
# 作用：把 val 的圖片「移回」train（不刪除任何圖片），再重新隨機切分一次 val。
import random
import shutil
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
TRAIN, VAL = DATA / "train", DATA / "val"
EXTS = (".jpg", ".jpeg", ".png")
VAL_RATIO = 0.2      # 每類抽 20% 當 val（400 張/種 → 80 張）
MIN_VAL = 4
SEED = 0

random.seed(SEED)


def unique_target(folder: Path, name: str) -> Path:
    """若同名檔案已存在，加後綴避免覆蓋。"""
    target = folder / name
    n = 1
    while target.exists():
        target = folder / f"{Path(name).stem}_dup{n}{Path(name).suffix}"
        n += 1
    return target


# 1. 把 val 全部移回 train
moved = 0
if VAL.exists():
    for cls_dir in sorted(p for p in VAL.iterdir() if p.is_dir()):
        back = TRAIN / cls_dir.name
        back.mkdir(parents=True, exist_ok=True)
        for p in cls_dir.iterdir():
            if p.suffix.lower() in EXTS:
                shutil.move(str(p), unique_target(back, p.name))
                moved += 1
        if not any(cls_dir.iterdir()):
            cls_dir.rmdir()          # 只刪空資料夾
    print(f"已將 val 的 {moved} 張圖移回 train")

# 2. 重新切分
VAL.mkdir(exist_ok=True)
for cls_dir in sorted(p for p in TRAIN.iterdir() if p.is_dir()):
    imgs = sorted(p for p in cls_dir.iterdir() if p.suffix.lower() in EXTS)
    n_val = max(MIN_VAL, round(len(imgs) * VAL_RATIO))
    out = VAL / cls_dir.name
    out.mkdir(parents=True, exist_ok=True)
    for p in random.sample(imgs, n_val):
        shutil.move(str(p), out / p.name)
    print(f"{cls_dir.name:<26} train {len(imgs) - n_val:>4} / val {n_val:>3}")
