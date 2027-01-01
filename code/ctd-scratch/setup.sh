#!/usr/bin/env bash
# Cài code gốc + YOLOv5 v7.0 (đã vá cho NumPy 2 / PyTorch >= 2.6) và tải yolov5s.pt (COCO).
set -e
cd "$(dirname "$0")"

[ -d comic-text-detector ] || git clone https://github.com/dmMaze/comic-text-detector
(cd comic-text-detector && git apply --check ../patches/comic-text-detector.patch 2>/dev/null \
    && git apply ../patches/comic-text-detector.patch || echo "patch code gốc: đã áp dụng hoặc không cần")

[ -d yolov5 ] || git clone --depth 1 --branch v7.0 https://github.com/ultralytics/yolov5
(cd yolov5 && git apply --check ../patches/yolov5-v7.0.patch 2>/dev/null \
    && git apply ../patches/yolov5-v7.0.patch || echo "patch yolov5: đã áp dụng hoặc không cần")

pip install -r requirements.txt
mkdir -p weights
# Điểm khởi đầu duy nhất: YOLOv5s train trên COCO (ảnh đời thực, không có truyện tranh)
[ -f weights/yolov5s.pt ] || curl -L -o weights/yolov5s.pt \
    https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s.pt
# Model cũ: CHỈ để so sánh ở bước cuối, không dùng để train
[ -f weights/comictextdetector_old.pt ] || curl -L -o weights/comictextdetector_old.pt \
    https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.2.1/comictextdetector.pt
echo "Xong. Tiếp theo: ./run_all.sh /đường/dẫn/Manga109"
