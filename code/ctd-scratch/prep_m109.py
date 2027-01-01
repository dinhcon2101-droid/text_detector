"""Chuyển Manga109 (XML + ảnh) sang định dạng YOLO cho bài toán phát hiện chữ.

Trỏ --root thẳng vào thư mục Manga109 đã giải nén:
    <root>/annotations/<Book>.xml
    <root>/annotations_COO/<Book>.xml      (tuỳ chọn, dùng với --with-sfx)
    <root>/images/<Book>/000.jpg ...

Đầu ra:
    <out>/images/{train,val}/<Book>_<idx>[_R|_L].jpg
    <out>/labels/{train,val}/<cùng tên>.txt   (class cx cy w h, chuẩn hoá 0-1)
    <out>.yaml

Lớp nhãn:
    0 text  - lời thoại / chữ kể chuyện (annotations/, thẻ <text>)
    1 sfx   - chữ hiệu ứng (annotations_COO/, thẻ <onomatopoeia>, polygon -> box)

--split-spread: Manga109 lưu ảnh dạng 2 trang đôi. Cắt đôi cho giống trang
truyện trên điện thoại. Truyện Nhật đọc phải → trái nên _R là trang trước.

Chia val THEO BỘ TRUYỆN: các tập cùng bộ (LoveHina_vol01 / _vol14...) luôn
nằm cùng phía để tránh rò rỉ nét vẽ giữa train và val.
"""
import argparse
import random
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import cv2


def series_of(book):
    return re.sub(r"_vol\d+$", "", book)


def text_boxes(page):
    return [[int(e.get(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
            for e in page.findall("text")]


def sfx_boxes(page):
    """COO lưu polygon x0,y0,x1,y1,... -> lấy bounding box."""
    out = []
    for e in page.findall("onomatopoeia"):
        xs = [int(v) for k, v in e.attrib.items() if re.fullmatch(r"x\d+", k)]
        ys = [int(v) for k, v in e.attrib.items() if re.fullmatch(r"y\d+", k)]
        if xs and ys:
            out.append([min(xs), min(ys), max(xs), max(ys)])
    return out


def to_yolo(boxes, x0, w, h, min_px=4):
    """Cắt box vào vùng [x0, x0+w) rồi chuẩn hoá. Bỏ box bị cắt còn quá nhỏ."""
    lines = []
    for cls, (xmin, ymin, xmax, ymax) in boxes:
        xmin, xmax = max(xmin, x0) - x0, min(xmax, x0 + w) - x0
        ymin, ymax = max(ymin, 0), min(ymax, h)
        if xmax - xmin < min_px or ymax - ymin < min_px:
            continue
        lines.append(f"{cls} {(xmin + xmax) / 2 / w:.6f} {(ymin + ymax) / 2 / h:.6f} "
                     f"{(xmax - xmin) / w:.6f} {(ymax - ymin) / h:.6f}")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw", help="thư mục Manga109")
    ap.add_argument("--out", default="data/m109")
    ap.add_argument("--split-spread", action="store_true")
    ap.add_argument("--with-sfx", action="store_true", help="thêm lớp sfx từ annotations_COO")
    ap.add_argument("--val-series", type=int, default=10,
                    help="số bộ truyện dành cho val")
    ap.add_argument("--val-ratio", type=float, default=0.15,
                    help="dùng khi chỉ có ít truyện: chia ngẫu nhiên theo trang")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--splits", help="thư mục chứa train.txt / val.txt / test.txt (từ make_splits.py)")
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    classes = ["text", "sfx"] if args.with_sfx else ["text"]
    books = sorted(p.stem for p in (root / "annotations").glob("*.xml"))

    rng = random.Random(args.seed)
    all_series = sorted({series_of(b) for b in books})
    by_series = len(all_series) > args.val_series
    val_series = set(rng.sample(all_series, args.val_series)) if by_series else set()

    fixed = {}
    if args.splits:
        for name in ("train", "val", "test"):
            f = Path(args.splits) / f"{name}.txt"
            if f.exists():
                fixed.update({l.strip(): name for l in f.read_text(encoding="utf8").splitlines() if l.strip()})
        skipped = [b for b in books if b not in fixed]
        if skipped:
            print(f"Bỏ qua {len(skipped)} truyện không có trong file chia tập:", ", ".join(skipped[:10]))
        books = [b for b in books if b in fixed]

    stats = defaultdict(lambda: [0, 0, 0])  # ảnh, text, sfx
    missing, no_coo = [], []
    for book in books:
        pages = ET.parse(root / "annotations" / f"{book}.xml").getroot().find("pages")
        coo_pages = {}
        if args.with_sfx:
            coo_path = root / "annotations_COO" / f"{book}.xml"
            if coo_path.exists():
                for p in ET.parse(coo_path).getroot().find("pages"):
                    coo_pages[int(p.get("index"))] = p
            else:
                no_coo.append(book)

        for page in pages:
            idx = int(page.get("index"))
            img_path = root / "images" / book / f"{idx:03d}.jpg"
            if not img_path.exists():
                missing.append(str(img_path))
                continue
            if fixed:
                split = fixed[book]
            elif by_series:
                split = "val" if series_of(book) in val_series else "train"
            else:
                split = "val" if rng.random() < args.val_ratio else "train"

            img = cv2.imread(str(img_path))
            H, W = img.shape[:2]
            boxes = [(0, b) for b in text_boxes(page)]
            if idx in coo_pages:
                boxes += [(1, b) for b in sfx_boxes(coo_pages[idx])]

            half = W // 2
            parts = [("_R", half, W - half), ("_L", 0, half)] if args.split_spread else [("", 0, W)]
            for suffix, x0, w in parts:
                name = f"{book}_{idx:03d}{suffix}"
                (out / "images" / split).mkdir(parents=True, exist_ok=True)
                (out / "labels" / split).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), img[:, x0:x0 + w],
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                lines = to_yolo(boxes, x0, w, H)
                # trang không có chữ vẫn giữ (file nhãn rỗng) = ảnh negative
                (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines))
                st = stats[split]
                st[0] += 1
                for l in lines:
                    st[1 + int(l[0])] += 1

    (out.parent / f"{out.name}.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\n"
        + ("test: images/test\n" if stats.get("test") else "")
        + 
        f"names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(classes)))

    if by_series and not fixed:
        print("Bộ truyện val:", ", ".join(sorted(val_series)))
    for s, (n_img, n_text, n_sfx) in stats.items():
        print(f"{s}: {n_img} ảnh, {n_text} text" + (f", {n_sfx} sfx" if args.with_sfx else ""))
    if missing:
        print(f"Thiếu {len(missing)} ảnh (có trong XML nhưng không có file):", *missing[:10], sep="\n  ")
    if no_coo:
        print(f"{len(no_coo)} truyện không có file COO:", ", ".join(no_coo[:10]))


if __name__ == "__main__":
    main()
