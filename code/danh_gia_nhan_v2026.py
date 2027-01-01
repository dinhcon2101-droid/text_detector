"""Đo riêng hai loại lỗi nhãn mà Manga109-v2026 đã sửa, trên tập test.

  Khung gộp : một khung trong nhãn 2021 chứa từ 2 khung trở lên trong nhãn v2026.
              Model "tách đúng" khi mỗi khung v2026 trong nhóm khớp một khung dự đoán riêng (IoU >= 0,5),
              và "gộp" khi một khung dự đoán phủ >= 70% của ít nhất 2 khung trong nhóm.
  Khung thêm: khung v2026 không có khung 2021 nào phủ tới 10%. Model "tìm thấy" khi IoU >= 0,5.

    python danh_gia_nhan_v2026.py --root <Manga109> --test <splits/test.txt> --model <file.onnx> [--pages 100]

Cần: numpy, opencv-python, onnxruntime. Trang được chọn ngẫu nhiên với seed cố định,
nên mọi model được chấm trên cùng một tập trang. Ngưỡng mặc định của comic-text-detector: 0,4 và NMS 0,35.
"""
import argparse
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

OLD, NEW = "annotations.v2021.12.30", "annotations"


def area(a):
    return max(1, (a[2] - a[0]) * (a[3] - a[1]))


def inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def iou(a, b):
    i = inter(a, b)
    return i / (area(a) + area(b) - i)


def load(root, version, book):
    """{số trang: (rộng, [khung])} theo toạ độ trang đôi."""
    pages = ET.parse(root / version / f"{book}.xml").getroot().find("pages")
    return {int(p.get("index")): (int(p.get("width")), [tuple(int(t.get(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
                                                       for t in p.findall("text")]) for p in pages}


def cases(root, books):
    """Các trang đơn có khung gộp hoặc khung thêm. Khung được đưa về toạ độ trang đơn."""
    out = []
    for book in books:
        old, new = load(root, OLD, book), load(root, NEW, book)
        for idx, (w, boxes) in sorted(new.items()):
            before = old.get(idx, (w, []))[1]
            groups = [[n for n in boxes if inter(o, n) >= 0.7 * area(n)] for o in before]
            groups = [g for g in groups if len(g) >= 2]
            added = [n for n in boxes if all(inter(o, n) < 0.1 * area(n) for o in before)]
            half = w // 2
            for x0, x1 in ((half, w), (0, half)):
                inside = lambda b: x0 <= (b[0] + b[2]) / 2 < x1
                move = lambda b: (b[0] - x0, b[1], b[2] - x0, b[3])
                g = [[move(b) for b in q] for q in groups if all(map(inside, q))]
                a = [move(b) for b in added if inside(b)]
                if g or a:
                    out.append((book, idx, x0, x1, g, a))
    return out


def predict(sess, img, conf=0.4, nms=0.35, size=1024):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = round(w * r), round(h * r)
    canvas = np.zeros((size, size, 3), np.uint8)
    canvas[:nh, :nw] = cv2.resize(img, (nw, nh))[:, :, ::-1]
    blk = sess.run(["blk"], {"images": canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255})[0][0]
    score = (blk[:, 4:5] * blk[:, 5:7]).max(1)
    blk, score = blk[score > conf], score[score > conf]
    xywh = np.c_[blk[:, 0] - blk[:, 2] / 2, blk[:, 1] - blk[:, 3] / 2, blk[:, 2:4]]
    keep = np.array(cv2.dnn.NMSBoxes(xywh.tolist(), score.tolist(), conf, nms)).flatten().astype(int)
    return [(x / r, y / r, (x + a) / r, (y + b) / r) for x, y, a, b in xywh[keep]]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pages", type=int, default=100, help="số trang đơn; 0 = tất cả")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    todo = cases(args.root, args.test.read_text(encoding="utf8").split())
    total = len(todo)
    if args.pages and args.pages < total:
        todo = random.Random(0).sample(todo, args.pages)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = args.threads
    opt.add_session_config_entry("session.set_denormal_as_zero", "1")  # thiếu dòng này CPU chậm hơn hàng chục lần
    sess = ort.InferenceSession(args.model, opt, providers=["CPUExecutionProvider"])

    n_group = split = merged = n_add = found = 0
    for book, idx, x0, x1, groups, added in todo:
        img = cv2.imdecode(np.fromfile(args.root / "images" / book / f"{idx:03d}.jpg", np.uint8), cv2.IMREAD_COLOR)
        pred = predict(sess, img[:, x0:x1])
        for g in groups:
            n_group += 1
            used = set()
            for b in g:
                hit = [i for i, p in enumerate(pred) if i not in used and iou(p, b) >= 0.5]
                if hit:
                    used.add(max(hit, key=lambda i: iou(pred[i], b)))
            split += len(used) == len(g)
            merged += any(sum(inter(p, b) >= 0.7 * area(b) for b in g) >= 2 for p in pred)
        for b in added:
            n_add += 1
            found += any(iou(p, b) >= 0.5 for p in pred)

    print(f"{Path(args.model).name}: {len(todo)}/{total} trang")
    print(f"  khung gộp : {n_group} nhóm | tách đúng {split} ({split / max(n_group, 1):.1%}) | gộp {merged} ({merged / max(n_group, 1):.1%})")
    print(f"  khung thêm: {n_add} khung | tìm thấy {found} ({found / max(n_add, 1):.1%})")


if __name__ == "__main__":
    main()
