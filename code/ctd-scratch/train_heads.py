"""Train UNet (mask) và DBNet (dòng chữ) TỪ ĐẦU bằng chính train_seg.py / train_db.py của repo gốc.

Tham số mặc định = đúng phần __main__ tác giả dùng (chỉ thay đường dẫn dữ liệu):
  seg: imgsz 1024, 120 epoch, lr0 0.004, lrf 0.005, wd 2e-5, batch 4 x tích luỹ 4, neg 0.3, size_range [0.85, 1.1]
  db : imgsz 1024, 160 epoch, lr0 0.01,  lrf 0.002, wd 2e-5, batch 4 x tích luỹ 4, loss bce

    python train_heads.py seg --blk weights/blk_new.ckpt
    python train_heads.py db  --blk weights/blk_new.ckpt --unet weights/unet_new.ckpt
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["seg", "db"])
    ap.add_argument("--repo", default="comic-text-detector")
    ap.add_argument("--blk", required=True, help="block detector (định dạng {'weights','cfg'})")
    ap.add_argument("--unet", help="UNet đã train (bắt buộc cho db)")
    ap.add_argument("--data", default="data/m109")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--logger", default="none", choices=["none", "wandb"])
    ap.add_argument("--resume", help="ckpt *_last.ckpt để train tiếp khi bị ngắt; 'auto' = tự tìm trong --ckpt-dir")
    ap.add_argument("--ckpt-dir", help="lưu ckpt last/best thẳng vào đây sau MỖI epoch (vd. Google Drive trên Colab)")
    ap.add_argument("--out", default="weights")
    args = ap.parse_args()

    abs_ = lambda p: p if p is None or Path(p).is_absolute() else str((ROOT / p).resolve())
    data, out = Path(abs_(args.data)), Path(abs_(args.out))
    out.mkdir(parents=True, exist_ok=True)
    blk, unet = abs_(args.blk), abs_(args.unet)
    names = {"seg": ("unet_last.ckpt", "unet_best.ckpt"), "db": ("db_last.ckpt", "db_best.ckpt")}[args.stage]
    ckpt_dir = Path(abs_(args.ckpt_dir)) if args.ckpt_dir else None
    if args.resume == "auto":
        cand = ckpt_dir / names[0] if ckpt_dir else None
        resume = str(cand) if cand and cand.exists() else None
        print("resume:", resume or "không có ckpt cũ -> train từ đầu")
    else:
        resume = abs_(args.resume)

    sys.path.insert(0, abs_(args.repo))
    os.chdir(abs_(args.repo))  # code gốc lưu ckpt vào 'data/...' tương đối theo repo
    if ckpt_dir:
        # code gốc ghi data/<tên>.ckpt mỗi epoch -> trỏ symlink sang ckpt_dir để không mất khi phiên bị ngắt
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        for n in names:
            link = Path("data") / n
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(ckpt_dir / n)
    torch.set_flush_denormal(True)
    if not torch.cuda.is_available():  # train_db.py gọi tensor.cuda() cứng; chỉ để chạy thử trên CPU
        torch.Tensor.cuda = lambda self, *a, **k: self

    common = dict(train_img_dir=[str(data / "images/train")], val_img_dir=[str(data / "images/val")],
                  imgsz=args.imgsz, cache=False)
    if args.stage == "seg":
        import train_seg as T
        hyp = yaml.safe_load(open("data/train_hyp.yaml", encoding="utf8"))
        hyp["data"].update(common, train_mask_dir=str(data / "masks"), val_mask_dir=str(data / "masks"))
        hyp["data"]["aug_param"].update(neg=0.3, size_range=[0.85, 1.1])
        hyp["train"].update(lr0=args.lr or 0.004, lrf=0.005, weight_decay=2e-5, epochs=args.epochs or 120)
        hyp["model"]["weights"] = blk
        result = ("data/unet_best.ckpt", "unet_new.ckpt")
    else:
        if not unet:
            raise SystemExit("db cần --unet (kết quả bước seg)")
        import train_db as T
        hyp = yaml.safe_load(open("data/train_db_hyp.yaml", encoding="utf8"))
        hyp["data"].update(common, train_mask_dir=str(data / "lines"), val_mask_dir=str(data / "lines"),
                           num_workers=args.workers)
        hyp["train"].update(lr0=args.lr or 0.01, lrf=0.002, weight_decay=2e-5, epochs=args.epochs or 160, loss="bce")
        hyp["model"].update(weights=blk, unet_weights=unet, db_weights="")
        result = ("data/db_best.ckpt", "db_new.ckpt")

    hyp["train"].update(batch_size=args.batch, accumulation_steps=args.accum)
    hyp["logger"]["type"] = args.logger
    hyp["resume"].update(resume_training=bool(resume), ckpt=resume or "")
    print(f"[{args.stage}] {'train tiếp' if resume else 'từ đầu'} | epochs={hyp['train']['epochs']} lr0={hyp['train']['lr0']} "
          f"imgsz={args.imgsz} batch={args.batch}x{args.accum}")
    T.train(hyp)

    shutil.copy(result[0], out / result[1])
    print("->", out / result[1])


if __name__ == "__main__":
    main()
