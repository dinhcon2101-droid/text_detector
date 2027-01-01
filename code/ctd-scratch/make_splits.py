"""Chia 109 truyện Manga109 thành train / val / test THEO BỘ TRUYỆN, ghi ra file text để sửa tay.

    python make_splits.py --root /đường/dẫn/Manga109                 # chia ngẫu nhiên (seed cố định)
    python make_splits.py --root ... --test-list my_test_books.txt   # tự chọn tập test

Đầu ra: splits/train.txt, splits/val.txt, splits/test.txt (mỗi dòng 1 tên truyện).
prep_m109.py --splits splits sẽ dùng đúng các file này.

Vì sao chia theo bộ: LoveHina_vol01 / vol14, SaladDays_vol01 / vol18... cùng tác giả, cùng nét vẽ.
Để 2 tập của cùng bộ ở 2 phía train / test thì điểm test bị thổi phồng.

Để so sánh công bằng với comictextdetector.pt cũ (từng train trên ảnh Manga109-s):
đặt vào test các truyện có trong Manga109 nhưng KHÔNG có trong Manga109-s.
"""
import argparse
import random
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path


def series_of(book):
    return re.sub(r"_vol\d+$", "", book)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="thư mục Manga109 (cần annotations/)")
    ap.add_argument("--out", default="splits")
    ap.add_argument("--val", type=int, default=8, help="số BỘ truyện cho val")
    ap.add_argument("--test", type=int, default=8, help="số BỘ truyện cho test (bỏ qua nếu có --test-list)")
    ap.add_argument("--test-list", help="file danh sách truyện test do bạn chọn")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.root)
    books = sorted(p.stem for p in (root / "annotations").glob("*.xml"))
    no_img = [b for b in books if not any((root / "images" / b).glob("*.jpg"))]
    if no_img:
        print(f"Cảnh báo: {len(no_img)}/{len(books)} truyện chưa có ảnh trong images/ -> bỏ qua:",
              ", ".join(no_img[:8]) + (" ..." if len(no_img) > 8 else ""))
        books = [b for b in books if b not in no_img]
    if not books:
        raise SystemExit("Không có truyện nào có ảnh trong images/<tên truyện>/*.jpg")
    groups = defaultdict(list)
    for b in books:
        groups[series_of(b)].append(b)
    series = sorted(groups)
    rng = random.Random(args.seed)
    # ít truyện (dữ liệu thử): giới hạn số bộ cho val/test để train vẫn còn dữ liệu
    cap = max(1, len(series) // 5)
    args.val, args.test = min(args.val, cap), min(args.test, cap)

    if args.test_list:
        wanted = [l.strip() for l in open(args.test_list, encoding="utf8") if l.strip()]
        unknown = [b for b in wanted if b not in books]
        if unknown:
            raise SystemExit(f"Không có trong annotations/: {unknown}")
        test_s = {series_of(b) for b in wanted}  # kéo theo cả các tập cùng bộ
    else:
        test_s = set(rng.sample(series, min(args.test, max(len(series) - 2, 0))))
    rest = [s for s in series if s not in test_s]
    val_s = set(rng.sample(rest, min(args.val, max(len(rest) - 1, 0))))
    if len(series) < args.val + args.test + 10:
        print(f"Cảnh báo: chỉ có {len(series)} bộ truyện có ảnh — quá ít để chia train/val/test có ý nghĩa.")

    out = Path(args.out); out.mkdir(exist_ok=True)
    split_of = {s: "test" if s in test_s else "val" if s in val_s else "train" for s in series}
    lists = defaultdict(list)
    for s in series:
        lists[split_of[s]] += groups[s]

    for name in ("train", "val", "test"):
        (out / f"{name}.txt").write_text("\n".join(sorted(lists[name])) + "\n")
        n_pages = n_text = 0
        for b in lists[name]:
            pages = ET.parse(root / "annotations" / f"{b}.xml").getroot().find("pages")
            n_pages += len(pages)
            n_text += sum(len(p.findall("text")) for p in pages)
        print(f"{name:5}: {len(lists[name]):3} truyện, {n_pages:5} trang đôi (~{2 * n_pages} trang đơn), {n_text:6} box chữ")


if __name__ == "__main__":
    main()
