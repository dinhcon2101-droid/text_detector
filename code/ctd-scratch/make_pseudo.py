"""Sinh nhãn yếu (weak supervision) cho đầu mask (UNet) và đầu dòng chữ (DBNet).

Repo gốc tạo nhãn này bằng model có sẵn. Ở đây không cần model nào:
mọi thứ suy ra từ box chữ của Manga109 + xử lý ảnh.

Đầu vào: kết quả của prep_m109.py (data/m109/images, data/m109/labels)
Đầu ra (cùng quy ước tên như repo gốc):
    data/m109/masks/mask-<name>.png   0 = nền, 255 = chữ, 127 = bỏ qua (vùng SFX)
    data/m109/lines/line-<name>.txt   mỗi dòng: x1 y1 x2 y2 x3 y3 x4 y4 (pixel)

Cách làm, cho từng box lớp text:
  1. Otsu nhị phân hoá trong box, tự đảo nếu chữ sáng trên nền tối.
  2. Bỏ thành phần liên thông lớn chạm mép box (viền bóng thoại lọt vào).
  3. Chiếu mực theo trục x (chữ dọc) hoặc y (chữ ngang) để tách từng cột/dòng.
     Cột hẹp hơn 45% cột chính = furigana -> vẫn tính vào mask nhưng không thành dòng.
Box SFX: chữ hiệu ứng lẫn với nét vẽ, Otsu không tách được -> đánh dấu 127 (ignore)
để cả hai loss không phạt model ở đó.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def read_yolo(label_path, w, h):
    out = []
    for line in label_path.read_text().split("\n"):
        if not line.strip():
            continue
        c, cx, cy, bw, bh = map(float, line.split())
        x0, y0 = int(round((cx - bw / 2) * w)), int(round((cy - bh / 2) * h))
        x1, y1 = int(round((cx + bw / 2) * w)), int(round((cy + bh / 2) * h))
        out.append((int(c), max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)))
    return out


def ink_mask(gray_crop):
    """Trả về mask 0/1 của nét chữ trong box."""
    if gray_crop.size == 0:
        return np.zeros_like(gray_crop)
    blur = cv2.GaussianBlur(gray_crop, (3, 3), 0)
    t, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # chữ thường là thiểu số pixel trong box: nếu phần tối chiếm đa số -> chữ sáng trên nền tối
    dark = blur < t
    ink = ~dark if dark.mean() > 0.5 else dark
    ink = ink.astype(np.uint8)

    h, w = ink.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        touch_lr = x == 0 or x + bw == w
        touch_tb = y == 0 or y + bh == h
        # viền bóng thoại: chạm mép và là vệt mảnh chạy dọc theo mép đó
        sliver_v = touch_lr and bh > 0.3 * h and bh > 4 * bw
        sliver_h = touch_tb and bw > 0.3 * w and bw > 4 * bh
        sparse = (touch_lr or touch_tb) and (bw > 0.9 * w or bh > 0.9 * h) and area < 0.25 * bw * bh
        if sliver_v or sliver_h or sparse:
            ink[lab == i] = 0
    return ink


def segments(profile, min_gap=2):
    """Tách các đoạn liên tiếp có mực trên profile 1D."""
    on = profile > 0
    segs, start, gap = [], None, 0
    for i, v in enumerate(on):
        if v:
            if start is None:
                start = i
            gap = 0
            end = i
        elif start is not None:
            gap += 1
            if gap >= min_gap:
                segs.append((start, end + 1))
                start = None
    if start is not None:
        segs.append((start, end + 1))
    return segs


def split_lines(ink, x0, y0):
    """Chia box thành các cột (chữ dọc) hoặc dòng (chữ ngang) -> list quad."""
    h, w = ink.shape
    if ink.sum() == 0:
        return []
    vertical = not (w > 1.6 * h)
    axis_profile = ink.sum(0) if vertical else ink.sum(1)
    noise = max(1, 0.02 * (h if vertical else w))
    segs = segments((axis_profile > noise).astype(np.uint8), min_gap=max(2, int(0.01 * max(h, w))))
    if not segs:
        return []
    widths = np.array([b - a for a, b in segs])
    main = np.percentile(widths, 75)  # độ rộng cột "chuẩn"; furigana hẹp hơn hẳn
    # đoạn rộng bất thường = nhiều cột dính nhau (do nét vẽ/gạch bóng) -> chia đều
    fixed = []
    for a, b in segs:
        k = int(round((b - a) / main)) if (b - a) > 1.6 * main else 1
        fixed += [(a + (b - a) * j // k, a + (b - a) * (j + 1) // k) for j in range(k)]
    quads = []
    for a, b in fixed:
        if b - a < 0.45 * main:  # furigana / dấu chấm lẻ
            continue
        sub = ink[:, a:b] if vertical else ink[a:b, :]
        cross = sub.sum(1) if vertical else sub.sum(0)
        idx = np.nonzero(cross)[0]
        if len(idx) == 0:
            continue
        c0, c1 = idx[0], idx[-1] + 1
        if vertical:
            X0, X1, Y0, Y1 = a, b, c0, c1
        else:
            X0, X1, Y0, Y1 = c0, c1, a, b
        X0, X1, Y0, Y1 = X0 + x0, X1 + x0, Y0 + y0, Y1 + y0
        quads.append([X0, Y0, X1, Y0, X1, Y1, X0, Y1])
    return quads


def process(img_path, label_path, mask_dir, line_dir):
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    mask = np.zeros((h, w), np.uint8)
    lines = []
    boxes = read_yolo(label_path, w, h)
    for c, x0, y0, x1, y1 in boxes:
        if c != 0 or x1 - x0 < 3 or y1 - y0 < 3:
            continue
        ink = ink_mask(img[y0:y1, x0:x1])
        mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], ink * 255)
        lines += split_lines(ink, x0, y0)
    # nới nhẹ nét chữ (mask của repo gốc cũng hơi dày hơn nét thật)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    for c, x0, y0, x1, y1 in boxes:
        if c == 1:  # sfx -> ignore
            region = mask[y0:y1, x0:x1]
            region[region == 0] = 127
    name = img_path.stem
    cv2.imwrite(str(mask_dir / f"mask-{name}.png"), mask)
    (line_dir / f"line-{name}.txt").write_text("\n".join(" ".join(map(str, q)) for q in lines))
    return len(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/m109")
    args = ap.parse_args()
    data = Path(args.data)
    mask_dir, line_dir = data / "masks", data / "lines"
    mask_dir.mkdir(exist_ok=True)
    line_dir.mkdir(exist_ok=True)
    n_img = n_line = 0
    for img_path in sorted((data / "images").glob("*/*.jpg")):
        label_path = data / "labels" / img_path.parent.name / f"{img_path.stem}.txt"
        n_line += process(img_path, label_path, mask_dir, line_dir)
        n_img += 1
    print(f"{n_img} ảnh, {n_line} dòng chữ -> {mask_dir}, {line_dir}")


if __name__ == "__main__":
    main()
