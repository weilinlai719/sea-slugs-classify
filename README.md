# sea-slugs-classify

用 YOLOv8 分類模型辨識 9 種海蛞蝓（後鰓類），並提供「偵測裁切 → 分類」的兩段式實驗流程。

## 辨識的物種

| # | 學名 |
|---|------|
| 1 | *Atagema spongiosa* |
| 2 | *Bullina lineata* |
| 3 | *Hydatina amplustre* |
| 4 | *Hydatina physis* |
| 5 | *Pleurobranchus peronii* |
| 6 | *Sebadoris fragilis* |
| 7 | *Spurilla braziliana* |
| 8 | *Tayuva lilacina* |
| 9 | *Vayssierea felis* |

## 專案結構

```
sea-slugs-classify/
├── yolo_seaslugs.py     # 訓練 + 驗證 + test 準確率比對 + 分頁預測圖
├── fetch_gbif.py        # 依學名從 GBIF 補圖（自動去重、過濾過小的圖）
├── resplit_val.py       # 把 val 移回 train 後重新切分，不刪除任何圖片
├── contact_sheets.py    # 每類做縮圖總覽，方便人工檢查標籤與圖片品質
├── detector.py          # 兩段式第一段：OWLv2 零樣本偵測並裁出正方形
├── crop_dataset.py      # 把 data/ 裁成 data_crop/，保留原本的切分
├── predict_photo.py     # 原始照片 → 偵測裁切 → 分類，計算端到端準確率
└── data/                # 資料集（不在版控內，見下方說明）
    ├── train/<學名>/
    ├── val/<學名>/
    └── test/<學名>/     # 資料夾名稱 = 正確答案
```

## 環境

- Python 3.x，建議有 NVIDIA GPU（開發環境為 RTX 4050 筆電）
- 套件：

```bash
python -m pip install ultralytics torch pillow matplotlib requests datasets transformers
```

## 資料集

**資料集不放在這個 repo。** `.gitignore` 已排除 `data/`、`data_crop/`、模型權重與快取檔。
- [訓練檔案與結果](https://drive.google.com/drive/folders/1CRZeQYP0uk7Nf8aCTq2CvIrWCM0ozcTw?usp=sharing)
資料來源：

1. 自行蒐集的照片
2. [`sasha/australian_sea_slugs`](https://huggingface.co/datasets/sasha/australian_sea_slugs)（Hugging Face，只取其中與上表重疊的物種）
3. [GBIF](https://www.gbif.org/) 公開紀錄的照片，用 `fetch_gbif.py` 依學名下載

> 這些圖片各有自己的授權條款，本 repo 不重新散布圖片；使用或公開前請先確認各來源的授權。

目錄格式（YOLO 分類格式）：每個類別一個子資料夾，資料夾名稱就是類別名稱。目標是每種約 400 張，實際張數依各物種在公開來源中的可用數量而定。

## 使用流程

### A. 準備資料

```bash
python fetch_gbif.py          # 補圖到 data/train/<學名>/
python contact_sheets.py      # 產生縮圖總覽，人工刪除錯誤、標本、過小的圖
python resplit_val.py         # 切出 val（每類約 20%）
```

另外自行準備 `data/test/<學名>/`，每種 20～30 張，且不可和 train/val 重複（`yolo_seaslugs.py` 預測前會檢查完全相同的檔案）。

### B. 單段式（直接分類原圖）

把 `yolo_seaslugs.py` 的 `DATA_NAME` 設成 `"data"`，然後：

```bash
python yolo_seaslugs.py
```

訓練完會輸出 val Top-1、test 整體與各類別準確率、最常見的混淆，並把預測結果分頁存成圖片（答對綠字、答錯紅字並標出正確答案）。

### C. 兩段式（先偵測裁切，再分類）

許多照片中動物很小、背景複雜，因此先用零樣本偵測模型裁出動物再分類：

```bash
python crop_dataset.py --limit 5            # 先小量試跑，輸出到 data_crop_preview/
python contact_sheets.py data_crop_preview  # 確認框得對不對
python crop_dataset.py                      # 全部裁切，輸出到 data_crop/
```

再把 `yolo_seaslugs.py` 的 `DATA_NAME` 設成 `"data_crop"` 訓練，最後用原始照片做端到端測試：

```bash
python predict_photo.py                     # 預設跑 data/test
```

偵測不到動物，或裁出來太小的圖，在 train/val 會被排除；test 則保留原圖，避免準確率被美化。

## 設定重點

- 訓練參數集中在 `yolo_seaslugs.py` 上方：`MODEL_NAME`、`EPOCHS`、`PATIENCE`、`IMGSZ`、`BATCH`
- 偵測參數在 `detector.py` 上方：`MIN_SCORE`（偵測門檻）、`PAD`（裁切留邊）、`QUERIES`（查詢文字）
- 不建議開啟 `cache`：資料夾內圖片解析度較高時，快取會佔用大量記憶體或硬碟

## 結果

測試集共 125 張（9 種，每種 12～17 張），以 `data/test/<學名>/` 的資料夾名稱為正確答案。

| 方法 | 模型 | Val Top-1 | Test Top-1 | 95% 信賴區間 |
|------|------|-----------|-----------|--------------|
| 單段式（原圖） | YOLOv8s-cls | | 106/125 = **84.80%** | ±6.3% |
| 兩段式（偵測裁切後） | YOLOv8s-cls | | 108/125 = **86.40%** | ±6.0% |

### 各類別準確率（Test）

| 物種 | 測試張數 | 原圖 | 裁切後 |
|------|---------|------|--------|
| *Sebadoris fragilis* | 15 | 8 (53.3%) | 9 (60.0%) |
| *Tayuva lilacina* | 15 | 10 (66.7%) | 10 (66.7%) |
| *Pleurobranchus peronii* | 14 | 12 (85.7%) | 10 (71.4%) |
| *Atagema spongiosa* | 12 | 10 (83.3%) | 11 (91.7%) |
| *Vayssierea felis* | 15 | 13 (86.7%) | 14 (93.3%) |
| *Hydatina physis* | 13 | 12 (92.3%) | 13 (100%) |
| *Bullina lineata* | 12 | 12 (100%) | 12 (100%) |
| *Hydatina amplustre* | 12 | 12 (100%) | 12 (100%) |
| *Spurilla braziliana* | 17 | 17 (100%) | 17 (100%) |

兩段式整體只比原圖多答對 2 張，差距落在信賴區間內，**無法確定兩段式真的比較好**。
裁切對 *Atagema*、*Vayssierea*、*Hydatina physis*、*Sebadoris* 各多對 1 張，但 *Pleurobranchus peronii* 少對 2 張。
兩種做法都以 *Sebadoris fragilis* 和 *Tayuva lilacina* 最弱。

## 已知限制

- 部分物種外觀接近（例如同屬的 *Hydatina amplustre* 與 *Hydatina physis*），容易互相混淆
- 網路來源的照片可能有鑑定錯誤，標籤雜訊會限制準確率上限
- 零樣本偵測不保證每張都成功，對很小或保護色強的個體可能失敗
