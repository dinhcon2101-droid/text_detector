"""Gộp 3 phần đã fine-tune thành 1 model đúng định dạng comic-text-detector, rồi xuất ONNX.

    python export_ctd.py --blk weights/blk_ft.ckpt --unet weights/unet_ft.ckpt --db weights/db_ft.ckpt \
                         --out weights/comictextdetector_ft.pt

Kết quả dùng thay trực tiếp cho file gốc:
    weights/comictextdetector_ft.pt        -> inference.py / BallonsTranslator / manga-image-translator
    weights/comictextdetector_ft.pt.onnx   -> cv2.dnn / onnxruntime (output: blk, seg, det như bản gốc)
"""
import argparse
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="comic-text-detector")
    ap.add_argument("--blk", required=True)
    ap.add_argument("--unet", required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", default="weights/comictextdetector_ft.pt")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--no-onnx", action="store_true")
    args = ap.parse_args()

    p = lambda x: str((ROOT / x).resolve())
    load = lambda x: torch.load(p(x), map_location="cpu", weights_only=False)
    merged = {"blk_det": load(args.blk), "text_seg": load(args.unet)["weights"], "text_det": load(args.db)["weights"]}
    out = p(args.out)
    torch.save(merged, out)
    print("model:", out)
    if args.no_onnx:
        return

    sys.path.insert(0, p(args.repo))
    os.chdir(p(args.repo))
    from basemodel import TextDetBase
    model = TextDetBase(out, device="cpu", act="leaky").eval()
    im = torch.zeros(1, 3, args.imgsz, args.imgsz)
    with torch.no_grad():
        model(im)  # khởi tạo grid của Detect
    torch.onnx.export(model, im, out + ".onnx", opset_version=14, dynamo=False,
                      input_names=["images"], output_names=["blk", "seg", "det"])
    import onnx
    onnx.checker.check_model(onnx.load(out + ".onnx"))
    print("onnx :", out + ".onnx")


if __name__ == "__main__":
    main()
