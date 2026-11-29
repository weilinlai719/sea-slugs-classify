# predict_photo.py —— 兩段式完整流程：原始照片 → 偵測裁切 → 分類
# 用法：
#   python predict_photo.py                      # 預設跑 data/test（原始未裁切的圖）
#   python predict_photo.py 某個資料夾 --model runs_data_crop/train/weights/best.pt
# 資料夾底下若有「類別名」子資料夾，會自動計算「端到端」準確率（含偵測失敗的情況）。
import argparse
import os
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageOps
from ultralytics import YOLO

from detector import SlugDetector

BASE = Path(__file__).resolve().parent
DEVICE = 0 if torch.cuda.is_available() else "cpu"
EXTS = (".jpg", ".jpeg", ".png")


def latest_model():
    cands = sorted(BASE.glob("runs_data_crop/*/weights/best.pt"), key=os.path.getmtime)
    return cands[-1] if cands else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default=str(BASE / "data" / "test"))
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=str(BASE / "predict_out"))
    args = ap.parse_args()

    folder = Path(args.folder)
    model_path = Path(args.model) if args.model else latest_model()
    if model_path is None or not model_path.exists():
        raise FileNotFoundError("找不到分類模型，請先用 data_crop 訓練（yolo_seaslugs.py）")
    print(f"分類模型：{model_path}")

    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)
    det = SlugDetector()
    clf = YOLO(str(model_path))
    name_map = {n.strip().lower(): n for n in clf.names.values()}

    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTS)
    print(f"共 {len(files)} 張\n")

    per_total, per_ok, confusions = Counter(), Counter(), Counter()
    det_total = det_ok = full_total = full_ok = 0

    for i, p in enumerate(files):
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        crop, score, box = det.crop(im)
        detected = crop is not None
        r = clf.predict(source=crop if detected else im, verbose=False, device=DEVICE)[0]
        pred = r.names[r.probs.top1]
        conf = r.probs.top1conf.item()

        true = None
        if p.parent != folder:
            true = name_map.get(p.parent.name.strip().lower())
        if true is not None:
            ok = pred == true
            per_total[true] += 1
            per_ok[true] += ok
            if not ok:
                confusions[(true, pred)] += 1
            if detected:
                det_total += 1
                det_ok += ok
            else:
                full_total += 1
                full_ok += ok

        # 存標註圖：有偵測到就畫框
        draw_im = im.copy()
        d = ImageDraw.Draw(draw_im)
        if detected and box is not None:
            d.rectangle(box, outline="lime", width=max(3, im.size[0] // 200))
        tag = f"{pred} {conf:.0%}" + ("" if detected else " (no det)")
        d.rectangle((0, 0, 8 * len(tag) + 12, 24), fill="black")
        d.text((6, 6), tag, fill="white")
        draw_im.thumbnail((1024, 1024))
        draw_im.save(out_dir / f"{i:04d}_{pred.replace(' ', '_')}.jpg", quality=90)

        mark = "" if true is None else ("  ✓" if pred == true else f"  ✗ (答案: {true})")
        print(f"{p.name:<28}{pred:<24}{conf:>6.1%}  det={score:.2f}{mark}")

    total = sum(per_total.values())
    if total:
        ok = sum(per_ok.values())
        print("\n" + "=" * 50)
        print(f"端到端準確率：{ok}/{total} = {ok / total:.2%}")
        if det_total:
            print(f"  有偵測到動物：{det_ok}/{det_total} = {det_ok / det_total:.2%}")
        if full_total:
            print(f"  偵測失敗改用原圖：{full_ok}/{full_total} = {full_ok / full_total:.2%}")
        print(f"\n{'Class':<26}{'正確/總數':>10}{'準確率':>9}")
        for n in sorted(per_total, key=lambda n: per_ok[n] / per_total[n]):
            print(f"{n:<26}{per_ok[n]:>5}/{per_total[n]:<4}{per_ok[n] / per_total[n]:>9.1%}")
        if confusions:
            print("\n最常見的錯誤（正確答案 → 被預測成）：")
            for (t, pr), n in confusions.most_common(8):
                print(f"  {t}  →  {pr}   × {n}")
    print(f"\n標註圖已存到：{out_dir}")


if __name__ == "__main__":
    main()
