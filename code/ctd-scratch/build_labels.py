"""Sinh nhãn cho train TỪ ĐẦU bằng code gốc — KHÔNG dùng model cũ nào (tránh kế thừa dữ liệu cũ).

Đầu vào: thư mục dạng YOLO (kết quả prep_m109.py, hoặc dữ liệu mới của bạn cùng định dạng):
    <data>/images/{train,val}/*.jpg
    <data>/labels/{train,val}/*.txt     dòng: "cls cx cy w h" (0-1); cls 0 = text, 1 = sfx

Đầu ra đúng định dạng repo gốc:
    <data>/masks/mask-<tên>.png        -> train_seg.py   (0 / 255)
    <data>/lines/line-<tên>.txt        -> train_db.py    (8 số pixel / dòng; trang không có dòng: không tạo file)
    data/yolov5/{images,labels}/...    -> YOLOv5, lớp ['eng', 'ja'] như model gốc (chữ Manga109 = 'ja')

Mask/dòng suy ra từ box text bằng xử lý ảnh (make_pseudo.py): Otsu trong box, bỏ viền bóng thoại,
chiếu mực để tách cột, bỏ furigana.
"""
import argparse
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

from make_pseudo import ink_mask, read_yolo, split_lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/m109")
    ap.add_argument("--yolo-out", default="data/yolov5")
    ap.add_argument("--text-class", type=int, default=1, help="lớp YOLO cho chữ: 1 = 'ja', 0 = 'eng'")
    ap.add_argument("--sfx", choices=["skip", "mask", "mask+box"], default="skip",
                    help="skip: SFX không vào nhãn nào (giống model gốc khoanh khung); "
                         "mask: SFX vào mask; mask+box: SFX vào cả mask và khung")
    args = ap.parse_args()

    data, yolo = Path(args.data), Path(args.yolo_out)
    (data / "masks").mkdir(exist_ok=True)
    (data / "lines").mkdir(exist_ok=True)
    st = dict(img=0, lines=0, no_line_pages=0)

    for split in [x for x in ("train", "val", "test") if (data / "images" / x).exists()]:
        (yolo / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo / "labels" / split).mkdir(parents=True, exist_ok=True)
        for p in sorted((data / "images" / split).glob("*.jpg")):
            gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            h, w = gray.shape
            boxes = read_yolo(data / "labels" / split / f"{p.stem}.txt", w, h)

            mask = np.zeros((h, w), np.uint8)
            lines, yl = [], []
            for c, x0, y0, x1, y1 in boxes:
                if x1 - x0 < 3 or y1 - y0 < 3:
                    continue
                is_sfx = c == 1
                if is_sfx and args.sfx == "skip":
                    continue
                ink = ink_mask(gray[y0:y1, x0:x1])
                mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], ink * 255)
                if not is_sfx:
                    lines += split_lines(ink, x0, y0)
                if not is_sfx or args.sfx == "mask+box":
                    yl.append(f"{args.text_class} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} "
                              f"{(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
            mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
            cv2.imwrite(str(data / "masks" / f"mask-{p.stem}.png"), mask)

            lf = data / "lines" / f"line-{p.stem}.txt"
            if lines:  # db_dataset.py gốc lỗi với file nhãn rỗng -> trang trống thì không tạo file
                lf.write_text("\n".join(" ".join(str(int(v)) for v in q) for q in lines))
                st["lines"] += len(lines)
            else:
                lf.unlink(missing_ok=True)
                st["no_line_pages"] += 1

            # YOLOv5 tìm nhãn cạnh đường dẫn THẬT của ảnh -> hardlink thay vì symlink
            dst = yolo / "images" / split / p.name
            if not dst.exists():
                try:
                    os.link(p, dst)
                except OSError:
                    shutil.copy2(p, dst)
            (yolo / "labels" / split / f"{p.stem}.txt").write_text("\n".join(yl))
            st["img"] += 1

    (yolo.parent / f"{yolo.name}.yaml").write_text(
        f"path: {yolo.resolve()}\ntrain: images/train\nval: images/val\n"
        + ("test: images/test\n" if (yolo / "images" / "test").exists() else "")
        + "nc: 2\nnames: ['eng', 'ja']\n")
    print(st)


if __name__ == "__main__":
    main()
