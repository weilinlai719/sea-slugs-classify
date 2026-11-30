# run_origin.py —— 原圖（data/）版本的執行檔
# 可以放在專案資料夾，或專案底下任何子資料夾（例如 predict_pages_origin/），都能執行。
import sys
from pathlib import Path


def find_root():
    here = Path(__file__).resolve().parent
    for d in (here, *here.parents):
        if (d / "yolo_seaslugs.py").exists():
            return d
    raise FileNotFoundError("找不到 yolo_seaslugs.py，請把這個檔案放在專案資料夾或其子資料夾內")


sys.path.insert(0, str(find_root()))
import yolo_seaslugs  # noqa: E402

if __name__ == "__main__":   # Windows 的 DataLoader 需要這行
    yolo_seaslugs.main("origin")
