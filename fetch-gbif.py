# fetch_gbif.py
import requests, time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
TRAIN = BASE_DIR / "data" / "train"
SPECIES = [
    "Atagema spongiosa", "Bullina lineata", "Hydatina amplustre",
    "Hydatina physis", "Pleurobranchus peronii", "Sebadoris fragilis",
    "Spurilla braziliana", "Tayuva lilacina", "Vayssierea felis",
]
PER_SPECIES = 200   # 每種最多抓幾張

for sp in SPECIES:
    out = TRAIN / sp
    out.mkdir(parents=True, exist_ok=True)
    have = len(list(out.glob("*")))
    r = requests.get("https://api.gbif.org/v1/occurrence/search", params={
        "scientificName": sp, "mediaType": "StillImage", "limit": 300}, timeout=30)
    urls = [] 
    for occ in r.json().get("results", []):
        for m in occ.get("media", []):
            if m.get("type") == "StillImage" and m.get("identifier"):
                urls.append(m["identifier"])
    urls = list(dict.fromkeys(urls))   # 去重
    print(f"{sp}: GBIF 找到 {len(urls)} 張圖網址")
    for u in urls:
        if have >= PER_SPECIES:
            break
        try:
            img = requests.get(u, timeout=20)
            if img.status_code == 200 and len(img.content) > 5000:
                (out / f"gbif_{have:04d}.jpg").write_bytes(img.content)
                have += 1
        except requests.RequestException:
            pass
        time.sleep(0.2)
    print(f"  {sp} 目前共 {have} 張")