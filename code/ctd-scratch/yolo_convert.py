"""Chuyển block detector giữa định dạng của comic-text-detector và YOLOv5 chính thức (v7.0).

    # blk_det trong comictextdetector.pt -> checkpoint YOLOv5 để fine-tune bằng yolov5/train.py
    python yolo_convert.py to-yolov5 weights/comictextdetector.pt weights/blk_yolov5.pt

    # best.pt sau fine-tune -> định dạng {'weights', 'cfg'} mà code gốc (train_seg/train_db/export) đọc
    python yolo_convert.py to-ctd yolov5/runs/train/blk_ft/weights/best.pt weights/blk_ft.ckpt
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["to-yolov5", "to-ctd"])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--yolov5", default="yolov5", help="thư mục repo ultralytics/yolov5 v7.0")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.yolov5).resolve()))
    from models.yolo import Model  # của YOLOv5 chính thức

    if args.mode == "to-yolov5":
        blk = torch.load(args.src, map_location="cpu", weights_only=False)["blk_det"]
        model = Model(blk["cfg"])
        model.load_state_dict(blk["weights"], strict=True)
        model.names = ["eng", "ja"]  # lớp của model gốc (TextDetector.lang_list)
        model.nc = 2
        torch.save({"model": model.half(), "ema": None, "updates": None, "optimizer": None,
                    "epoch": -1, "best_fitness": None, "opt": None, "git": None,
                    "date": datetime.now().isoformat()}, args.dst)
    else:
        ck = torch.load(args.src, map_location="cpu", weights_only=False)
        model = (ck.get("ema") or ck["model"]).float()
        torch.save({"weights": model.state_dict(), "cfg": model.yaml}, args.dst)
    print(f"{args.mode}: {args.src} -> {args.dst}")


if __name__ == "__main__":
    main()
