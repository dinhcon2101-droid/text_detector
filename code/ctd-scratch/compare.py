"""So sánh model gốc và model fine-tune trên tập val, chấm theo box THẬT của Manga109.

    python compare.py weights/comictextdetector.pt weights/comictextdetector_ft.pt --vis 4

- Khung chữ: precision / recall / F1 ở IoU ≥ 0.5 so với box text Manga109.
- Mask: tỉ lệ pixel mask nằm NGOÀI mọi box text/sfx (báo nhầm) và tỉ lệ box text có mask.
- Dòng: tỉ lệ dòng nằm ngoài box text (báo nhầm) và tỉ lệ box text có ít nhất 1 dòng.
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from make_pseudo import read_yolo

ROOT = Path(__file__).resolve().parent


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-6)


def inside(pt, b, pad=0.1):
    x, y = pt
    w, h = b[2] - b[0], b[3] - b[1]
    return b[0] - pad * w <= x <= b[2] + pad * w and b[1] - pad * h <= y <= b[3] + pad * h


def evaluate(det, imgs, data, vis_dir=None, tag="", split="val"):
    s = dict(tp=0, n_pred=0, n_gt=0, mask_out=0, mask_all=0, box_masked=0,
             line_out=0, line_all=0, box_lined=0, n_text=0)
    for k, p in enumerate(imgs):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gt = read_yolo(data / "labels" / split / f"{p.stem}.txt", w, h)
        text = [b[1:] for b in gt if b[0] == 0]
        anyb = [b[1:] for b in gt]
        _, mask, blks = det(img, keep_undetected_mask=True)  # mask đã refine (bản inference.py dùng)
        mask = mask > 127

        preds = [list(map(int, b.xyxy)) for b in blks]
        used = set()
        for pb in preds:
            best = max(range(len(text)), key=lambda i: iou(pb, text[i]), default=None)
            if best is not None and best not in used and iou(pb, text[best]) >= 0.5:
                used.add(best)
        s["tp"] += len(used); s["n_pred"] += len(preds); s["n_gt"] += len(text)

        inbox = np.zeros((h, w), bool)
        for x0, y0, x1, y1 in anyb:
            inbox[max(y0 - 4, 0):y1 + 4, max(x0 - 4, 0):x1 + 4] = True
        s["mask_all"] += mask.sum(); s["mask_out"] += (mask & ~inbox).sum()
        s["box_masked"] += sum(mask[y0:y1, x0:x1].mean() > 0.02 for x0, y0, x1, y1 in text if x1 > x0 and y1 > y0)

        lines = [np.array(l).reshape(4, 2) for b in blks for l in b.lines]
        s["line_all"] += len(lines)
        s["line_out"] += sum(not any(inside(q.mean(0), b) for b in text) for q in lines)
        s["box_lined"] += sum(any(inside(q.mean(0), b, 0) for q in lines) for b in text)
        s["n_text"] += len(text)

        if vis_dir is not None and k < vis_dir[1]:
            v = img.copy(); v[mask] = (0, 0, 255)
            for b in text:
                cv2.rectangle(v, tuple(b[:2]), tuple(b[2:]), (0, 200, 255), 1)
            for pb in preds:
                cv2.rectangle(v, tuple(pb[:2]), tuple(pb[2:]), (0, 170, 0), 2)
            for q in lines:
                cv2.polylines(v, [q.astype(np.int32)], True, (255, 0, 0), 2)
            cv2.putText(v, tag, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 0, 255), 3)
            cv2.imwrite(str(vis_dir[0] / f"{p.stem}_{tag}.jpg"), v)

    P = s["tp"] / max(s["n_pred"], 1); R = s["tp"] / max(s["n_gt"], 1)
    return {"khung P": P, "khung R": R, "khung F1": 2 * P * R / max(P + R, 1e-6),
            "mask ngoài box": s["mask_out"] / max(s["mask_all"], 1),
            "box có mask": s["box_masked"] / max(s["n_text"], 1),
            "dòng ngoài box": s["line_out"] / max(s["line_all"], 1),
            "box có dòng": s["box_lined"] / max(s["n_text"], 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--repo", default="comic-text-detector")
    ap.add_argument("--data", default="data/m109")
    ap.add_argument("--split", default="test", help="test (nếu có) hoặc val")
    ap.add_argument("--vis", type=int, default=0, help="lưu ảnh so sánh cho N trang đầu")
    args = ap.parse_args()
    data = (ROOT / args.data).resolve()
    split = args.split if (data / "images" / args.split).exists() else "val"
    imgs = sorted((data / "images" / split).glob("*.jpg"))
    print(f"chấm trên tập {split}: {len(imgs)} ảnh")
    vis = ROOT / "compare_vis"; vis.mkdir(exist_ok=True)
    models = [str((ROOT / m).resolve()) for m in args.models]

    torch.set_flush_denormal(True)
    sys.path.insert(0, str((ROOT / args.repo).resolve())); os.chdir(ROOT / args.repo)
    from inference import TextDetector
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = {}
    for m in models:
        det = TextDetector(model_path=m, input_size=1024, device=dev, act="leaky")
        rows[Path(m).name] = evaluate(det, imgs, data, (vis, args.vis), Path(m).stem, split)
    keys = list(next(iter(rows.values())).keys())
    print(f"{'':28}" + "".join(f"{k:>16}" for k in keys))
    for name, r in rows.items():
        print(f"{name:28}" + "".join(f"{r[k]:16.3f}" for k in keys))


if __name__ == "__main__":
    main()
