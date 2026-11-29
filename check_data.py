# check_data.py
from pathlib import Path

TRAIN = Path(__file__).resolve().parent / "data" / "train"
for d in sorted(p for p in TRAIN.iterdir() if p.is_dir()):
    files = [f for f in d.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")]
    hf = sum(f.name.startswith("hf_") for f in files)
    print(f"{d.name:<25} 共 {len(files):>3} 張（其中資料集匯入 {hf} 張）")