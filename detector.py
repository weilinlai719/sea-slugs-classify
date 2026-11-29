# detector.py —— 兩段式的「第一段」：零樣本偵測海蛞蝓並裁出正方形
# 用 Hugging Face transformers 的 OWLv2，不需要自己標框或訓練。
# 第一次執行會自動下載權重（需要網路）。
import torch
from transformers import Owlv2ForObjectDetection, Owlv2Processor

MODEL_ID = "google/owlv2-base-patch16-ensemble"
QUERIES = ["a sea slug", "a nudibranch"]   # 取各查詢中分數最高者
MIN_SCORE = 0.10                           # 低於此分數視為沒偵測到（可調 0.05~0.3）
PAD = 0.15                                 # 裁切時在框外多留的比例
MAX_SIDE = 1280                            # 偵測前先把長邊縮到這個大小（省記憶體）
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class SlugDetector:
    def __init__(self):
        self.processor = Owlv2Processor.from_pretrained(MODEL_ID)
        self.model = Owlv2ForObjectDetection.from_pretrained(MODEL_ID).to(DEVICE).eval()

    @torch.inference_mode()
    def detect(self, image):
        """回傳 (box, score)；box = (x0, y0, x1, y1)，單位是原圖像素。"""
        w0, h0 = image.size
        # 先縮小再丟進 processor：它會在原始解析度上做 float32 運算，大圖很吃 RAM
        small = image.copy()
        small.thumbnail((MAX_SIDE, MAX_SIDE))
        w, h = small.size
        scale = w / w0                                            # 小圖座標 → 原圖座標要除以它

        inputs = self.processor(text=[QUERIES], images=small, return_tensors="pt").to(DEVICE)
        out = self.model(**inputs)
        scores = out.logits[0].sigmoid().max(dim=-1).values      # (num_boxes,)
        best = int(scores.argmax())
        score = float(scores[best])
        cx, cy, bw, bh = out.pred_boxes[0, best].tolist()        # 相對「補成正方形後」的圖
        side = max(w, h)                                          # OWLv2 會在右/下補邊成正方形
        x0 = max(0.0, (cx - bw / 2) * side) / scale
        y0 = max(0.0, (cy - bh / 2) * side) / scale
        x1 = min(float(w), (cx + bw / 2) * side) / scale
        y1 = min(float(h), (cy + bh / 2) * side) / scale
        del inputs, out
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None, score
        return (x0, y0, x1, y1), score

    def crop(self, image, pad=PAD, min_score=MIN_SCORE):
        """回傳 (正方形裁切圖或 None, 分數, 框)。
        裁成正方形是因為 YOLO 分類會做 center crop，長方形會被切掉兩側。"""
        box, score = self.detect(image)
        if box is None or score < min_score:
            return None, score, box
        w, h = image.size
        x0, y0, x1, y1 = box
        side = max(x1 - x0, y1 - y0) * (1 + 2 * pad)
        side = min(side, w, h)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        left = min(max(cx - side / 2, 0), w - side)
        top = min(max(cy - side / 2, 0), h - side)
        crop = image.crop((int(left), int(top), int(left + side), int(top + side)))
        return crop, score, box
