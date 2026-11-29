# crop_dataset.py —— 把 data/ 裁切成 data_crop/（保留 train / val / test 的原有切分）
# 先小量試跑：  python crop_dataset.py --limit 5      → 輸出到 data_crop_preview/
# 確認裁得對再全部跑：  python crop_dataset.py          → 輸出到 data_crop/（可中斷後續跑）
import argparse
import csv
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

from detector import SlugDetector

BASE = Path(__file__).resolve().parent
SRC = BASE / "data"
EXTS = (".jpg", ".jpeg", ".png")
MIN_CROP_PX = 64                    # 裁出來的邊長小於此值 → 動物太小，視為不可用
OUT_MAX_SIDE = 640                  # 存檔前把長邊縮到這個大小（訓練只用 224~384，不需要大圖）
KEEP_FULL_SPLITS = ("test",)        # test 偵測失敗時保留原圖，這樣準確率才不會被美化
SPLIT_RENAME = {"valid": "val", "validation": "val"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="每個類別資料夾只處理前 N 張，輸出到 data_crop_preview")
    args = ap.parse_args()

    dst_root = BASE / ("data_crop_preview" if args.limit else "data_crop")
    dst_root.mkdir(exist_ok=True)
    det = SlugDetector()

    log_path = dst_root / "crop_log.csv"
    new_log = not log_path.exists()
    stats = Counter()
    per_dir = Counter()

    with open(log_path, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new_log:
            w.writerow(["split", "file", "status", "score", "box"])

        for split_dir in sorted(p for p in SRC.iterdir() if p.is_dir()):
            split = SPLIT_RENAME.get(split_dir.name, split_dir.name)
            files = sorted(p for p in split_dir.rglob("*") if p.suffix.lower() in EXTS)
            print(f"\n[{split}] {len(files)} 張")

            for i, p in enumerate(files, 1):
                if args.limit:
                    if per_dir[p.parent] >= args.limit:
                        continue
                    per_dir[p.parent] += 1

                rel = p.relative_to(split_dir).with_suffix(".jpg")
                dst = dst_root / split / rel
                if dst.exists():
                    stats[(split, "already_done")] += 1
                    continue

                try:
                    im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
                    crop, score, box = det.crop(im)
                except Exception as e:
                    stats[(split, "error")] += 1
                    w.writerow([split, str(rel), f"error: {e}", "", ""])
                    continue

                out, status = crop, "ok"
                if crop is None:
                    out, status = None, "no_detection"
                elif crop.size[0] < MIN_CROP_PX:
                    out, status = None, "too_small"
                if out is None and split in KEEP_FULL_SPLITS:
                    out, status = im, status + "_kept_full"

                if out is not None:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if max(out.size) > OUT_MAX_SIDE:
                        out = out.copy()
                        out.thumbnail((OUT_MAX_SIDE, OUT_MAX_SIDE))
                    out.save(dst, quality=95)

                stats[(split, status)] += 1
                w.writerow([split, str(rel), status, f"{score:.3f}",
                            "" if box is None else ",".join(f"{v:.0f}" for v in box)])
                if i % 50 == 0:
                    print(f"  {i}/{len(files)}", flush=True)

    print("\n===== 結果統計 =====")
    for (split, status), n in sorted(stats.items()):
        print(f"{split:<6}{status:<22}{n:>6}")
    print(f"\n輸出位置：{dst_root}")
    print("detect 失敗或太小的圖在 train/val 已被排除；完整紀錄見 crop_log.csv")


if __name__ == "__main__":
    main()
