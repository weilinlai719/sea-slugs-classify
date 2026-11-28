import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image
from ultralytics import YOLO

# ---------- 路徑設定 ----------
# 把這個檔案放在 sea slugs 資料夾，結構如下：
#   sea slugs/
#   ├── yolo_seaslugs.py
#   └── data/
#       ├── train/類別名/圖片
#       ├── valid/ 或 val/類別名/圖片
#       └── test/ (選用，要預測的圖片)
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TEST_DIR = DATA_DIR / "test"
RUNS_DIR = BASE_DIR / "runs"

# 有 GPU 就用第 0 張，否則用 CPU
DEVICE = 0 if torch.cuda.is_available() else "cpu"

MAX_PREDICT = 12   # 預測時最多隨機挑幾張圖來顯示
IMG_EXTS = (".jpg", ".jpeg", ".png")


def ensure_val_folder():
    val = DATA_DIR / "val"
    valid = DATA_DIR / "valid"
    if not val.exists() and (DATA_DIR / "validation").exists():
        return
    if not val.exists() and valid.exists():
        valid.rename(val)
        print("已將 sea slugs/valid 改名為 sea slugs/val（YOLO 才能辨識）")
    elif not val.exists():
        print("警告：找不到 val 資料夾，驗證會改用 test，若也沒有 test 則無法驗證")


def get_latest_model_path(base=RUNS_DIR):
    """自動找最新一次訓練的 best.pt"""
    if not base.exists():
        return None
    runs = sorted(base.iterdir(), key=os.path.getmtime)
    for run in reversed(runs):
        candidate = run / "weights" / "best.pt"
        if candidate.exists():
            return candidate
    return None


def collect_test_images():
    """test 底下可以直接放圖片，也可以是類別子資料夾，都會找。"""
    if not TEST_DIR.exists():
        return []
    paths = [str(p) for p in TEST_DIR.rglob("*") if p.suffix.lower() in IMG_EXTS]
    random.seed(0)
    if len(paths) > MAX_PREDICT:
        paths = random.sample(paths, MAX_PREDICT)
    return sorted(paths)


def main():
    print(f"工作目錄：{BASE_DIR}")
    print(f"使用裝置：{torch.cuda.get_device_name(0) if DEVICE == 0 else 'CPU'}")

    if not (DATA_DIR / "train").exists():
        raise FileNotFoundError(f"找不到訓練資料：{DATA_DIR / 'train'}")
    ensure_val_folder()

    model_path = get_latest_model_path()

    if model_path and model_path.exists():
        ans = input(f"偵測到模型：{model_path}，是否重新訓練？(y/n): ")
        retrain = ans.strip().lower() == "y"
    else:
        print("尚未訓練模型，開始訓練...")
        retrain = True

    if retrain:
        model = YOLO("yolov8n-cls.pt")
        model.train(
            data=str(DATA_DIR),
            epochs=20,
            imgsz=224,
            batch=32,
            patience=5,              # Early stopping
            device=DEVICE,
            project=str(RUNS_DIR),   # 輸出到 sea slugs/runs
        )
        model_path = get_latest_model_path()

    # 載入最佳模型
    model = YOLO(str(model_path))
    print(f"載入模型：{model_path}")

    # 驗證模型整體表現
    metrics = model.val(data=str(DATA_DIR), device=DEVICE)
    print(f"Top-1 Accuracy: {metrics.top1:.2%}")
    print(f"Top-5 Accuracy: {metrics.top5:.2%}")

    # 預測
    image_paths = collect_test_images()
    if not image_paths:
        print(f"{TEST_DIR} 找不到任何圖片，略過預測")
        return

    num_images = len(image_paths)
    print(f"預測 {num_images} 張圖片")
    results = list(model.predict(source=image_paths, stream=True, verbose=False, device=DEVICE))

    # 1. 文字輸出
    for path, r in zip(image_paths, results):
        probs = r.probs
        print("\n" + "=" * 40)
        print(f"檔案：{path}")
        print("=" * 40)
        print(f"{'Rank':<6} {'Class':<20} {'Conf':>8}")
        for rank, (idx, conf) in enumerate(zip(probs.top5, probs.top5conf.tolist()), 1):
            print(f"#{rank:<5} {r.names[idx]:<20} {conf:>7.2%}")

    # 2. 圖片 Grid 網格輸出
    ncols = 3
    nrows = (num_images + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows), squeeze=False)
    axes = axes.flatten()

    for i, (path, r) in enumerate(zip(image_paths, results)):
        probs = r.probs
        ax = axes[i]
        ax.imshow(Image.open(path).convert("RGB"))
        ax.axis("off")
        ax.set_title(f"{r.names[probs.top1]} ({probs.top1conf.item():.2%})",
                     fontsize=11, fontweight="bold")

    for j in range(num_images, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":  # Windows 上訓練必須有這行，否則 DataLoader 會報錯
    main()
