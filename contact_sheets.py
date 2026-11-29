# contact_sheets.py —— 放在 sea-slugs-classify 資料夾執行（不需要網路）
# 把每個類別的圖片做成縮圖總覽，方便快速檢查「認錯種、標本、背景太亂」的圖。
# 輸出：review_sheets/<類別>/page_01.png ...，每張縮圖下方有檔名，看到不對的就依檔名刪除。
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

import sys

# 用法：python contact_sheets.py            → 看 data
#       python contact_sheets.py data_crop_preview → 看裁切試跑結果
DATA_NAME = sys.argv[1] if len(sys.argv) > 1 else "data"
BASE = Path(__file__).resolve().parent
DATA = BASE / DATA_NAME
OUT = BASE / ("review_sheets" if DATA_NAME == "data" else f"review_sheets_{DATA_NAME}")
SPLITS = ("train",)          # 想連 val 一起看就改成 ("train", "val")
EXTS = (".jpg", ".jpeg", ".png")
NCOLS, NROWS = 8, 6          # 每頁 48 張
THUMB = 200

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans"]

classes = sorted({d.name for s in SPLITS for d in (DATA / s).iterdir() if d.is_dir()})

for cls in classes:
    files = []
    for s in SPLITS:
        d = DATA / s / cls
        if d.exists():
            files += sorted(p for p in d.iterdir() if p.suffix.lower() in EXTS)
    out_dir = OUT / cls
    out_dir.mkdir(parents=True, exist_ok=True)

    per_page = NCOLS * NROWS
    n_pages = max(1, (len(files) + per_page - 1) // per_page)
    for page in range(n_pages):
        chunk = files[page * per_page:(page + 1) * per_page]
        fig, axes = plt.subplots(NROWS, NCOLS, figsize=(2.2 * NCOLS, 2.5 * NROWS), squeeze=False)
        axes = axes.flatten()
        for ax, p in zip(axes, chunk):
            with Image.open(p) as im:
                im = im.convert("RGB")
                im.thumbnail((THUMB, THUMB))
                ax.imshow(im)
            ax.set_title(p.stem[-14:], fontsize=6)
            ax.axis("off")
        for ax in axes[len(chunk):]:
            ax.axis("off")
        fig.suptitle(f"{cls}  —  page {page + 1}/{n_pages}  （共 {len(files)} 張）", fontsize=11)
        fig.tight_layout()
        fig.savefig(out_dir / f"page_{page + 1:02d}.png", dpi=90)
        plt.close(fig)
    print(f"{cls}: {len(files)} 張 → {n_pages} 頁")

print(f"\n完成，請到 {OUT} 查看")
