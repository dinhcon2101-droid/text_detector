#!/usr/bin/env bash
# Train comic-text-detector MỚI từ đầu bằng code gốc. Không dùng comictextdetector.pt cũ để train.
# Dùng: ./run_all.sh /đường/dẫn/Manga109         (Manga109)
#       SKIP_PREP=1 ./run_all.sh                  (dữ liệu của bạn đã ở data/m109 dạng YOLO)
set -e
cd "$(dirname "$0")"
F=$PWD
NAME=${MODEL_NAME:-comictextdetector_new}   # tên model đầu ra: MODEL_NAME=ten_cua_ban ./run_all.sh ...
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

# --- 0. Dữ liệu -------------------------------------------------------------------
if [ -z "$SKIP_PREP" ]; then
  M109="${1:?truyền đường dẫn Manga109}"
  # chia tập theo bộ truyện; đã có splits/*.txt (vd. bạn tự sửa test.txt) thì giữ nguyên
  [ -f splits/train.txt ] || python make_splits.py --root "$M109" ${SPLIT_ARGS}
  python prep_m109.py --root "$M109" --out data/m109 --split-spread --with-sfx --splits splits
fi
python build_labels.py --data data/m109 ${LABEL_ARGS}

# --- 1. Block detector: YOLOv5s từ COCO -------------------------------------------
(cd yolov5 && python train.py --weights "$F/weights/yolov5s.pt" --data "$F/data/yolov5.yaml" \
    --hyp data/hyps/hyp.scratch-low.yaml --img 1024 --epochs ${YOLO_EPOCHS:-100} --batch ${YOLO_BATCH:-16} \
    --project "$F/runs" --name blk_new --exist-ok)
python yolo_convert.py to-ctd runs/blk_new/weights/best.pt weights/blk_new.ckpt

# --- 2. UNet từ đầu (train_seg.py gốc) ---------------------------------------------
python train_heads.py seg --blk weights/blk_new.ckpt ${SEG_ARGS}

# --- 3. DBNet từ đầu (train_db.py gốc) ---------------------------------------------
python train_heads.py db --blk weights/blk_new.ckpt --unet weights/unet_new.ckpt ${DB_ARGS}

# --- 4. Gộp + ONNX + so sánh với model cũ -----------------------------------------
python export_ctd.py --blk weights/blk_new.ckpt --unet weights/unet_new.ckpt --db weights/db_new.ckpt \
    --out "weights/$NAME.pt"
python compare.py weights/comictextdetector_old.pt "weights/$NAME.pt" --vis 6
