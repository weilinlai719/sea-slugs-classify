import hashlib
import os
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image
from ultralytics import YOLO

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ---------- 路徑設定 ----------
# 兩種模式（由 run_origin.py / run_crop.py 帶入，或 python yolo_seaslugs.py origin|crop）：
#   origin → 資料 data/       訓練結果 runs_origin/        預測結果 predict_pages_origin/<編號>/
#   crop   → 資料 data_crop/  訓練結果 runs_data_crop/     預測結果 predict_pages_data_crop/<編號>/
# 每次執行預測都會建立新的編號資料夾（1、2、3…），裡面有分頁網格圖與 report.txt。
BASE_DIR = Path(__file__).resolve().parent   # 專案根目錄（不管啟動檔放在哪都一樣）

MODES = {
    "origin": {"data": "data",      "runs": "runs_origin",    "pages": "predict_pages_origin"},
    "crop":   {"data": "data_crop", "runs": "runs_data_crop", "pages": "predict_pages_data_crop"},
}

MODE = DATA_DIR = TEST_DIR = RUNS_DIR = PAGES_DIR = None   # 由 configure() 設定

# 有 GPU 就用第 0 張，否則用 CPU
DEVICE = 0 if torch.cuda.is_available() else "cpu"

# ---------- 訓練設定 ----------
MODEL_NAME = "yolov8s-cls.pt"
EPOCHS = 50
PATIENCE = 10                   # Early stopping
IMGSZ = 224
BATCH = 32
WORKERS = 8

# ---------- 顯示設定 ----------
NCOLS = 4
NROWS = 3                       # 每頁 NCOLS * NROWS 張，圖多會自動分頁
SHOW_PAGES = False              # True: 每頁跳出視窗（關掉視窗看下一頁）；False: 只存檔
SHOW_ONLY_WRONG = False         # True: 只顯示預測錯誤的圖
WRONG_FIRST = True              # 錯誤的圖排在最前面

IMG_EXTS = (".jpg", ".jpeg", ".png")


def resolve_runs_dir(name):
    """訓練結果資料夾：優先用 runs_xxx；如果你的資料夾叫 run_xxx 也會自動認得。"""
    primary = BASE_DIR / name
    alt = BASE_DIR / name.replace("runs_", "run_", 1)
    return alt if (not primary.exists() and alt.exists()) else primary


def configure(mode):
    global MODE, DATA_DIR, TEST_DIR, RUNS_DIR, PAGES_DIR
    cfg = MODES[mode]
    MODE = mode
    DATA_DIR = BASE_DIR / cfg["data"]
    TEST_DIR = DATA_DIR / "test"
    RUNS_DIR = resolve_runs_dir(cfg["runs"])
    PAGES_DIR = BASE_DIR / cfg["pages"]


def next_run_name(base):
    """訓練用：回傳下一個編號（字串），資料夾由 Ultralytics 自己建立。"""
    nums = []
    if base.exists():
        nums = [int(p.name) for p in base.iterdir() if p.is_dir() and p.name.isdigit()]
    return str(max(nums, default=0) + 1)


def next_numbered_dir(base):
    """預測結果用：在 base 底下建立從 1 開始的下一個編號資料夾。"""
    base.mkdir(parents=True, exist_ok=True)
    d = base / next_run_name(base)
    d.mkdir()
    return d


class Tee:
    """同時輸出到終端機和檔案，用來存 report.txt。"""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def ensure_val_folder():
    val = DATA_DIR / "val"
    valid = DATA_DIR / "valid"
    if not val.exists() and (DATA_DIR / "validation").exists():
        return
    if not val.exists() and valid.exists():
        valid.rename(val)
        print(f"已將 {DATA_DIR.name}/valid 改名為 {DATA_DIR.name}/val（YOLO 才能辨識）")
    elif not val.exists():
        print("警告：找不到 val 資料夾，驗證會改用 test，若也沒有 test 則無法驗證")


def get_latest_model_path(base=None):
    """自動找最新一次訓練的 best.pt"""
    base = base or RUNS_DIR
    if not base.exists():
        return None
    runs = sorted(base.iterdir(), key=os.path.getmtime)
    for run in reversed(runs):
        candidate = run / "weights" / "best.pt"
        if candidate.exists():
            return candidate
    return None


def collect_test_samples():
    """回傳 [(圖片路徑, 正確類別或None)]。
    test/類別名/圖片 → 類別名即正確答案；直接放在 test/ 底下的圖片沒有答案。"""
    if not TEST_DIR.exists():
        return []
    samples = []
    for p in sorted(TEST_DIR.rglob("*")):
        if p.suffix.lower() not in IMG_EXTS:
            continue
        label = p.parent.name if p.parent != TEST_DIR else None
        samples.append((p, label))
    return samples


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_leakage(samples):
    """檢查 test 圖片是否和 train/val 有完全相同的檔案（資料外洩會讓準確率偏高）。"""
    seen = {}
    for split in ("train", "val", "valid", "validation"):
        d = DATA_DIR / split
        if not d.exists():
            continue
        for p in d.rglob("*"):
            if p.suffix.lower() in IMG_EXTS:
                seen[file_md5(p)] = p

    dups = []
    for path, _ in samples:
        h = file_md5(path)
        if h in seen:
            dups.append((path, seen[h]))

    if dups:
        print(f"\n警告：test 中有 {len(dups)} 張圖片和 train/val 內容完全相同，準確率會被高估：")
        for t, s in dups[:10]:
            print(f"  {t}  ==  {s}")
        if len(dups) > 10:
            print(f"  ...還有 {len(dups) - 10} 張")
    else:
        print("\n資料外洩檢查：test 與 train/val 沒有完全相同的檔案")


def predict_all(model, samples):
    """逐批預測，只保留需要的資訊（不把原圖留在記憶體裡）。"""
    paths = [str(p) for p, _ in samples]
    records = []
    stream = model.predict(source=paths, stream=True, verbose=False,
                           device=DEVICE, batch=16)
    for (path, true), r in zip(samples, stream):
        probs = r.probs
        records.append({
            "path": path,
            "true": true,
            "pred": r.names[probs.top1],
            "conf": probs.top1conf.item(),
            "correct": None,
        })
    return records


def evaluate(records, class_names):
    """比對預測與資料夾名稱，印出整體與各類別準確率。會把結果寫回 records['correct']。"""
    name_map = {n.strip().lower(): n for n in class_names.values()}
    unknown = Counter()
    per_total, per_ok, confusions = Counter(), Counter(), Counter()

    for rec in records:
        if rec["true"] is None:
            continue
        key = rec["true"].strip().lower()
        if key not in name_map:
            unknown[rec["true"]] += 1
            continue
        rec["true"] = name_map[key]
        rec["correct"] = rec["pred"] == rec["true"]
        per_total[rec["true"]] += 1
        if rec["correct"]:
            per_ok[rec["true"]] += 1
        else:
            confusions[(rec["true"], rec["pred"])] += 1

    print("\n" + "=" * 50)
    print("Test 準確率（以 test 底下的資料夾名稱為正確答案）")
    print("=" * 50)

    if unknown:
        print("警告：以下 test 資料夾名稱和模型類別對不上，已排除：")
        for name, n in unknown.items():
            print(f"  {name}（{n} 張）")

    total = sum(per_total.values())
    if total == 0:
        print("沒有可比對的 test 圖片（請確認 test 底下有類別子資料夾）")
        return

    ok = sum(per_ok.values())
    acc = ok / total
    margin = 1.96 * (acc * (1 - acc) / total) ** 0.5
    print(f"整體：{ok}/{total} = {acc:.2%}（95% 信賴區間約 ±{margin:.1%}）\n")

    print(f"{'Class':<26}{'正確/總數':>10}{'準確率':>9}")
    for name in sorted(per_total, key=lambda n: per_ok[n] / per_total[n]):
        a = per_ok[name] / per_total[name]
        print(f"{name:<26}{per_ok[name]:>5}/{per_total[name]:<4}{a:>9.1%}")

    missing = [n for n in class_names.values() if n not in per_total]
    if missing:
        print("\ntest 裡沒有這些類別的圖片：" + "、".join(missing))

    if confusions:
        print("\n最常見的錯誤（正確答案 → 被預測成）：")
        for (t, p), n in confusions.most_common(8):
            print(f"  {t}  →  {p}   × {n}")


def show_pages(records, out_dir):
    """分頁輸出網格圖；每頁存成 PNG 到 out_dir，必要時跳出視窗。"""
    items = list(records)
    if SHOW_ONLY_WRONG:
        items = [r for r in items if r["correct"] is False]
    if WRONG_FIRST:
        items.sort(key=lambda r: r["correct"] is not False)  # 錯的排前面（穩定排序）
    if not items:
        print("\n沒有要顯示的圖片")
        return

    per_page = NCOLS * NROWS
    n_pages = (len(items) + per_page - 1) // per_page
    print(f"\n共 {len(items)} 張圖，分成 {n_pages} 頁，存放於：{out_dir}")

    for page in range(n_pages):
        chunk = items[page * per_page:(page + 1) * per_page]
        fig, axes = plt.subplots(NROWS, NCOLS, figsize=(4 * NCOLS, 4 * NROWS), squeeze=False)
        axes = axes.flatten()

        for ax, rec in zip(axes, chunk):
            with Image.open(rec["path"]) as im:
                ax.imshow(im.convert("RGB"))
            ax.axis("off")
            title = f"{rec['pred']} ({rec['conf']:.0%})"
            if rec["correct"] is None:
                color = "black"
            else:
                color = "green" if rec["correct"] else "red"
                if not rec["correct"]:
                    title += f"\n正確答案：{rec['true']}"
            ax.set_title(title, fontsize=10, fontweight="bold", color=color)

        for ax in axes[len(chunk):]:
            ax.axis("off")

        fig.suptitle(f"[{MODE}] Page {page + 1}/{n_pages}", fontsize=12)
        fig.tight_layout()
        fig.savefig(out_dir / f"page_{page + 1:02d}.png", dpi=100)
        if SHOW_PAGES:
            plt.show()   # 關掉視窗後才會顯示下一頁
        plt.close(fig)


def run_report(model, model_path, out_dir):
    """驗證 + test 評估 + 分頁圖。這段的輸出會同時存成 out_dir/report.txt。"""
    print(f"時間：{datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"模式：{MODE}　資料夾：{DATA_DIR.name}　模型：{model_path}")

    metrics = model.val(data=str(DATA_DIR), device=DEVICE,
                        project=str(RUNS_DIR), name="val")
    print(f"Val Top-1 Accuracy: {metrics.top1:.2%}")

    samples = collect_test_samples()
    if not samples:
        print(f"{TEST_DIR} 找不到任何圖片，略過預測")
        return

    print(f"\n預測 test 全部 {len(samples)} 張圖片...")
    check_leakage(samples)
    records = predict_all(model, samples)

    # 先比對並計算準確率，再顯示圖片
    evaluate(records, model.names)
    show_pages(records, out_dir)


def main(mode=None):
    if mode is None:
        mode = sys.argv[1] if len(sys.argv) > 1 else input(f"資料模式（{' / '.join(MODES)}）：").strip()
    if mode not in MODES:
        raise SystemExit(f"不認得的模式：{mode}，請用 {' 或 '.join(MODES)}")
    configure(mode)

    print(f"工作目錄：{BASE_DIR}")
    print(f"模式：{MODE}　資料：{DATA_DIR}")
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
        model = YOLO(MODEL_NAME)
        model.train(
            data=str(DATA_DIR),
            epochs=EPOCHS,
            imgsz=IMGSZ,
            batch=BATCH,
            patience=PATIENCE,
            device=DEVICE,
            project=str(RUNS_DIR),
            name=next_run_name(RUNS_DIR),   # 訓練結果存成 1、2、3…
            workers=WORKERS,
            cache=False,
        )
        model_path = get_latest_model_path()

    # 載入最佳模型
    model = YOLO(str(model_path))
    print(f"載入模型：{model_path}")

    out_dir = next_numbered_dir(PAGES_DIR)
    with open(out_dir / "report.txt", "w", encoding="utf-8") as f:
        real_stdout = sys.stdout
        sys.stdout = Tee(real_stdout, f)
        try:
            run_report(model, model_path, out_dir)
        finally:
            sys.stdout = real_stdout
    print(f"\n報告與網格圖已存到：{out_dir}")


if __name__ == "__main__":  # Windows 上訓練必須有這行，否則 DataLoader 會報錯
    main()
