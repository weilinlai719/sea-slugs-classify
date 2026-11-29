# fetch_gbif.py —— 放在 sea-slugs-classify 資料夾執行
# 從 GBIF 依學名補圖到 data/train/<種名>，直到「train + val」達到 TARGET 張。
# 會和 train / val / test 現有圖片比對內容，重複的不會下載（避免資料外洩）。
import hashlib
import io
import time
from pathlib import Path

import requests
from PIL import Image

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
TARGET = 400                 # 每種目標張數（train + val）
MIN_SIDE = 224               # 太小的圖不要
EXTS = (".jpg", ".jpeg", ".png")
SPECIES = [
    "Atagema spongiosa", "Bullina lineata", "Hydatina amplustre",
    "Hydatina physis", "Pleurobranchus peronii", "Sebadoris fragilis",
    "Spurilla braziliana", "Tayuva lilacina", "Vayssierea felis",
]


def md5_bytes(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def list_images(folder: Path):
    return [p for p in folder.rglob("*") if p.suffix.lower() in EXTS] if folder.exists() else []


# 全部現有圖片（train/val/test）的雜湊，用來去重
seen = set()
for split in ("train", "val", "valid", "test"):
    for p in list_images(DATA / split):
        seen.add(md5_bytes(p.read_bytes()))
print(f"已載入 {len(seen)} 張現有圖片的雜湊")


def gbif_image_urls(species: str):
    """翻頁取得該物種所有有照片的紀錄 → (occurrenceKey, 圖片網址)。"""
    offset = 0
    while True:
        r = requests.get("https://api.gbif.org/v1/occurrence/search", params={
            "scientificName": species, "mediaType": "StillImage",
            "limit": 300, "offset": offset}, timeout=30)
        r.raise_for_status()
        data = r.json()
        for occ in data.get("results", []):
            for m in occ.get("media", []):
                if m.get("type") == "StillImage" and m.get("identifier"):
                    yield occ["key"], m["identifier"]
        if data.get("endOfRecords") or not data.get("results"):
            break
        offset += 300
        if offset >= 9000:          # GBIF 搜尋翻頁上限附近，避免無限迴圈
            break


for sp in SPECIES:
    train_dir = DATA / "train" / sp
    train_dir.mkdir(parents=True, exist_ok=True)
    have = len(list_images(train_dir)) + len(list_images(DATA / "val" / sp))
    print(f"\n{sp}: 目前 {have} 張，目標 {TARGET}")
    if have >= TARGET:
        continue

    added = 0
    for key, url in gbif_image_urls(sp):
        if have >= TARGET:
            break
        try:
            resp = requests.get(url, timeout=20)
            if resp.status_code != 200 or len(resp.content) < 5000:
                continue
            h = md5_bytes(resp.content)
            if h in seen:
                continue
            with Image.open(io.BytesIO(resp.content)) as im:
                if min(im.size) < MIN_SIDE:
                    continue
                im.convert("RGB").save(train_dir / f"gbif_{key}_{h[:8]}.jpg", quality=95)
            seen.add(h)
            have += 1
            added += 1
        except Exception:
            continue
        time.sleep(0.2)
    print(f"  新增 {added} 張，目前共 {have} 張" + ("（GBIF 上已無更多圖）" if have < TARGET else ""))
