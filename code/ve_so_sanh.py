"""Chạy hai model trên cùng một folder ảnh, vẽ khung và ghi số liệu từng trang.

    python ve_so_sanh.py --anh <folder ảnh> --cu <model cũ.onnx> --moi <model mới.onnx> --ra <folder kết quả>

Tạo ra:
  trang/<tên>_cu.jpg, <tên>_moi.jpg
                     ảnh gốc có vẽ khung. Ảnh truyện có bản quyền: chỉ để trên máy, không đăng lại.
  so_do/<tên>.svg    sơ đồ không có tranh: khung và vùng mask ở đúng vị trí.
  so_lieu.json       số khung, số dòng, diện tích mask, toạ độ khung.

Cần: numpy, opencv-python, onnxruntime. Ngưỡng mặc định của comic-text-detector: khung 0,4, NMS 0,35;
mask 0,3; dòng 0,6. Khung được đánh số theo độ tin cậy giảm dần.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

SIZE = 1024
EXTS = {".jpg", ".jpeg", ".png", ".webp"}
COLORS = {"cu": "#d9480f", "moi": "#1864ab"}  # khung của model cũ và mới
TITLES = {"cu": "Model cũ", "moi": "Model mới"}


def session(path, threads):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = threads
    opt.add_session_config_entry("session.set_denormal_as_zero", "1")  # thiếu dòng này CPU chậm hơn hàng chục lần
    return ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])


def predict(sess, img, conf=0.4, nms=0.35, mask_thr=0.3, line_thr=0.6):
    """(khung [x1, y1, x2, y2, điểm], mask bool, dòng [4 điểm]) theo toạ độ ảnh gốc."""
    h, w = img.shape[:2]
    r = min(SIZE / h, SIZE / w)
    nw, nh = round(w * r), round(h * r)
    canvas = np.zeros((SIZE, SIZE, 3), np.uint8)
    canvas[:nh, :nw] = cv2.resize(img, (nw, nh))[:, :, ::-1]
    blk, seg, det = sess.run(["blk", "seg", "det"], {"images": canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255})
    blk = blk[0]
    score = (blk[:, 4:5] * blk[:, 5:7]).max(1)
    blk, score = blk[score > conf], score[score > conf]
    xywh = np.c_[blk[:, 0] - blk[:, 2] / 2, blk[:, 1] - blk[:, 3] / 2, blk[:, 2:4]]
    keep = np.array(cv2.dnn.NMSBoxes(xywh.tolist(), score.tolist(), conf, nms)).flatten().astype(int)
    boxes = [[max(0, x / r), max(0, y / r), min(w, (x + a) / r), min(h, (y + b) / r), float(s)]
             for (x, y, a, b), s in zip(xywh[keep], score[keep])]
    mask = cv2.resize(seg[0, 0, :nh, :nw], (w, h)) > mask_thr
    prob = det[0, 0, :nh, :nw]
    lines = []
    for c in cv2.findContours((prob > 0.3).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        inside = np.zeros(prob.shape, np.uint8)
        cv2.drawContours(inside, [c], -1, 1, -1)
        if cv2.contourArea(c) >= 8 and cv2.mean(prob, inside)[0] >= line_thr:
            lines.append((cv2.boxPoints(cv2.minAreaRect(c)) / r).tolist())
    return sorted(boxes, key=lambda b: -b[4]), mask, lines


def outside_share(boxes, mask):
    """Phần diện tích mask không nằm trong khung nào của chính model đó."""
    covered = np.zeros(mask.shape, bool)
    for x1, y1, x2, y2, _ in boxes:
        covered[int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))] = True
    return float((mask & ~covered).sum() / max(mask.sum(), 1))


def draw_page(img, result, color):
    bgr = tuple(int(color[i:i + 2], 16) for i in (5, 3, 1))
    boxes, mask, lines = result
    out = img.copy()
    out[mask] = (out[mask] * 0.45 + np.array(bgr) * 0.55).astype(np.uint8)
    for i, (x1, y1, x2, y2, s) in enumerate(boxes):
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), bgr, 4)
        label = f"{i + 1}  {s:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        y = max(int(y1), th + 12)
        cv2.rectangle(out, (int(x1), y - th - 12), (int(x1) + tw + 8, y), bgr, -1)
        cv2.putText(out, label, (int(x1) + 4, y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def draw_svg(shape, results):
    """Hai trang cạnh nhau, không có tranh. Vùng xám là hình bao đã làm gọn của mask."""
    h, w = shape[:2]
    gap, top = 40, 90
    k = 480 / w  # mỗi trang rộng 480
    W, H = 2 * 480 + gap * 3, round(h * k + top + gap)
    size = f'width="{W}" height="{H}"'
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" {size} viewBox="0 0 {W} {H}" font-family="Segoe UI, Arial, sans-serif">',
           f'<rect {size} fill="#fff"/>']
    for n, (key, (boxes, mask, _)) in enumerate(results.items()):
        x0, color = gap + n * (480 + gap), COLORS[key]
        out.append(f'<text x="{x0}" y="40" font-size="22" font-weight="600" fill="#212529">{TITLES[key]}</text>')
        out.append(f'<text x="{x0}" y="68" font-size="16" fill="#495057">{len(boxes)} khung chữ · vùng xám: mask</text>')
        out.append(f'<g transform="translate({x0} {top})"><rect width="480" height="{h * k:.1f}" fill="#fff" stroke="#adb5bd"/>')
        blob = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
        d = ""
        for c in cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(c) >= 60:
                pts = cv2.approxPolyDP(c, 3, True).reshape(-1, 2) * k
                d += "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in pts) + "Z"
        out.append(f'<path d="{d}" fill="#ced4da"/>')
        for i, (x1, y1, x2, y2, s) in enumerate(boxes):
            out.append(f'<rect x="{x1 * k:.1f}" y="{y1 * k:.1f}" width="{(x2 - x1) * k:.1f}" height="{(y2 - y1) * k:.1f}" '
                       f'fill="{color}" fill-opacity="0.08" stroke="{color}" stroke-width="2"/>')
            out.append(f'<text x="{x1 * k + 1:.1f}" y="{max(y1 * k - 4, 13):.1f}" font-size="13" font-weight="600" fill="{color}">{i + 1}</text>')
        out.append("</g>")
    return "\n".join(out + ["</svg>", ""])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--anh", type=Path, required=True)
    ap.add_argument("--cu", type=Path, required=True)
    ap.add_argument("--moi", type=Path, required=True)
    ap.add_argument("--ra", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    for sub in ("trang", "so_do"):
        (args.ra / sub).mkdir(parents=True, exist_ok=True)
    sess = {"cu": session(args.cu, args.threads), "moi": session(args.moi, args.threads)}
    data = {}
    for path in sorted(p for p in args.anh.iterdir() if p.suffix.lower() in EXTS):
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        res = {key: predict(s, img) for key, s in sess.items()}
        for key in res:
            page = draw_page(img, res[key], COLORS[key])
            cv2.imencode(".jpg", page, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(args.ra / "trang" / f"{path.stem}_{key}.jpg")
        (args.ra / "so_do" / f"{path.stem}.svg").write_text(draw_svg(img.shape, res), encoding="utf-8", newline="\n")
        data[path.stem] = {"kich_thuoc": [img.shape[1], img.shape[0]], **{key: {
            "so_khung": len(b), "so_dong": len(l), "mask_phan_tram_trang": round(float(m.mean()) * 100, 2),
            "mask_ngoai_khung": round(outside_share(b, m), 3),
            "khung": [[round(v) for v in x[:4]] + [round(x[4], 3)] for x in b]} for key, (b, m, l) in res.items()}}
        print(path.name, {key: {k: v for k, v in data[path.stem][key].items() if k != "khung"} for key in res}, flush=True)
    (args.ra / "so_lieu.json").write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
