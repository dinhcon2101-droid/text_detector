# Train comic-text-detector MỚI từ đầu (code gốc, không dùng model cũ)

Dùng nguyên code train của [dmMaze/comic-text-detector](https://github.com/dmMaze/comic-text-detector)
(`train_seg.py`, `train_db.py`) và YOLOv5 v7.0 chính thức, nhưng **không kế thừa gì từ
`comictextdetector.pt`**: model cũ có thể đã train trên một phần dữ liệu của bạn.

| | Fine-tune (`ctd-finetune`) | **Train mới (gói này)** |
|---|---|---|
| Khởi tạo YOLO | `blk_det` của model cũ | `yolov5s.pt` (COCO: ảnh đời thực, không có truyện) |
| Khởi tạo UNet / DBNet | `text_seg` / `text_det` cũ | ngẫu nhiên |
| Nhãn mask / dòng | model cũ sinh ra | xử lý ảnh trong box thật (`build_labels.py`) |
| Model cũ dùng để | train + sinh nhãn | **chỉ so sánh ở bước cuối** |

Đầu ra `weights/comictextdetector_new.pt` (+ `.onnx`) có cùng định dạng file gốc.
Có thể dùng thay trực tiếp trong `inference.py`, BallonsTranslator, manga-image-translator.

## 0. Chạy trên Google Colab (không cần máy có GPU)
Dùng [`train_colab.ipynb`](../../notebook/train_colab.ipynb):
1. Tạo thư mục `MyDrive/ctd/` trên Google Drive, tải lên `ctd-scratch.zip` và `Manga109.zip`
   (nén thư mục Manga109, bên trong có `images/`, `annotations/`, `annotations_COO/`).
2. Mở `train_colab.ipynb` trên colab.research.google.com (File → Upload notebook).
3. Chọn *Runtime → Change runtime type → GPU*, rồi *Runtime → Run all*.
4. Khi phiên bị ngắt: mở lại và *Run all*. Phần đã xong được bỏ qua, phần đang dở train tiếp từ checkpoint trên Drive.

Notebook tự chọn batch theo VRAM: T4/L4 16 GB → YOLO 16, UNet/DBNet 4×4; A100 → 32 và 8×2.
Mặc định 50 / 30 / 40 epoch (sửa ở ô 1). Kết quả nằm ở `MyDrive/ctd/ckpt/comictextdetector_new.pt` (+ `.onnx`).

Nếu chạy trên máy riêng, bỏ qua mục này và làm theo mục 1.

## 1. Cài đặt (1 lần)
Cần: GPU NVIDIA ≥ 8 GB VRAM, Python 3.10/3.11, git, curl.
```bash
unzip ctd-scratch.zip && cd ctd-scratch
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # chọn bản CUDA hợp máy
./setup.sh
```
`setup.sh` sẽ:
- clone `comic-text-detector` và `yolov5` v7.0, rồi áp bản vá tương thích NumPy 2 / PyTorch ≥ 2.6 (bản vá không đổi logic train);
- tải `yolov5s.pt`;
- tải model cũ, chỉ để so sánh ở bước cuối.

## 2. Chuẩn bị dữ liệu

### Manga109: các thư mục cần dùng
```
Manga109/
├── books.txt              danh sách 109 truyện (= tên file XML = tên thư mục ảnh)
├── readme.txt             giấy phép + mô tả thư mục
├── images/<truyện>/000.jpg …       ảnh TRANG ĐÔI (thường 1654×1170)        ← DÙNG
├── annotations/<truyện>.xml        nhãn bản mới nhất (Manga109-v2026)       ← DÙNG
├── annotations_COO/<truyện>.xml    chữ hiệu ứng (SFX), dạng polygon          ← DÙNG
└── annotations.v2018/2020/2021…    nhãn các bản cũ                            ← KHÔNG dùng
```
Trong `annotations/<truyện>.xml`, mỗi `<page>` có 4 loại box:

| Thẻ | Nghĩa | Dùng? |
|---|---|---|
| `<text>` | khối chữ (lời thoại, lời kể), kèm nội dung chữ | **có**: nhãn khung chữ |
| `<frame>` | khung tranh | không |
| `<face>`, `<body>` | mặt / thân nhân vật (có id nhân vật) | không |

`annotations_COO/<truyện>.xml` có thẻ `<onomatopoeia x0 y0 … xN yN>`.
Script lấy bounding box của polygon làm nhãn lớp `sfx`.

Thống kê bộ nhãn đã dùng: 109 truyện, 10.619 trang đôi (khoảng 21 nghìn trang đơn),
159.598 box chữ, 61.465 SFX.
- Không box chữ nào vắt qua giữa trang đôi, nên cắt đôi trang (`--split-spread`) không làm mất nhãn.
- 548 trang không có chữ: giữ lại làm ảnh âm.
- 17 trang không có trong COO: script tự bỏ qua.
- 1 trang có kích thước khác (`MemorySeijin` trang 101): script đọc kích thước riêng từng trang nên không ảnh hưởng.

### Chia train / val / test
`make_splits.py` chia **theo bộ truyện**: 109 tập thuộc 104 bộ, và các tập cùng bộ luôn nằm cùng một phía.
Mặc định: 8 bộ cho val, 8 bộ cho test, phần còn lại cho train. Kết quả ghi ra `splits/*.txt`, sửa tay được.

**So sánh công bằng với model cũ.** `comictextdetector.pt` từng train trên ảnh **Manga109-s**
(87 trong 109 truyện, bản cho phép dùng thương mại). Khoảng 22 truyện còn lại model cũ chưa từng thấy.
Danh sách 87 truyện không công bố công khai. Nếu bạn có bản Manga109-s, hãy so `books.txt` của
hai bản để lấy các truyện chỉ có trong Manga109, ghi vào `my_test.txt`, rồi:
```bash
python make_splits.py --root /đường/dẫn/Manga109 --test-list my_test.txt
```
Tập test khi đó là nơi duy nhất so sánh model cũ với model mới mà không thiên vị model cũ.

### Dữ liệu khác (không phải Manga109)
Đưa về dạng YOLO rồi đặt vào `data/m109/`, sau đó chạy với `SKIP_PREP=1`:
```
data/m109/images/{train,val,test}/*.jpg     data/m109/labels/{train,val,test}/*.txt
```
Mỗi dòng trong file nhãn: `lớp cx cy w h` (giá trị 0–1), với lớp `0` = chữ, `1` = SFX.

## 3. Chạy
```bash
./run_all.sh /đường/dẫn/Manga109       # Manga109
SKIP_PREP=1 ./run_all.sh                # dữ liệu của bạn đã ở data/m109
```
Từng bước (nên chạy riêng lần đầu):

| Bước | Lệnh | Kết quả |
|---|---|---|
| 0a | `python make_splits.py --root M109` rồi `python prep_m109.py --root M109 --out data/m109 --split-spread --with-sfx --splits splits` | chia tập + ảnh + nhãn box |
| 0b | `python build_labels.py` | `masks/`, `lines/`, `data/yolov5/` |
| 1 | `cd yolov5 && python train.py --weights ../weights/yolov5s.pt --data $PWD/../data/yolov5.yaml --img 1024 --epochs 100 --batch 16 --project ../runs --name blk_new` | YOLO |
| 1b | `python yolo_convert.py to-ctd runs/blk_new/weights/best.pt weights/blk_new.ckpt` | đổi định dạng |
| 2 | `python train_heads.py seg --blk weights/blk_new.ckpt` | `weights/unet_new.ckpt` |
| 3 | `python train_heads.py db --blk weights/blk_new.ckpt --unet weights/unet_new.ckpt` | `weights/db_new.ckpt` |
| 4 | `python export_ctd.py --blk ... --unet ... --db ... --out weights/comictextdetector_new.pt` | `.pt` + `.onnx` |
| 5 | `python compare.py weights/comictextdetector_old.pt weights/comictextdetector_new.pt --vis 6` | so sánh trên tập test + `compare_vis/` |

Ở bước 1, nhớ `export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` trước khi chạy (`run_all.sh` đã tự đặt).

`train_heads.py` gọi thẳng `train()` của `train_seg.py` / `train_db.py` gốc,
với đúng tham số tác giả dùng trong `__main__`:
- **seg:** 120 epoch, lr 0.004;
- **db:** 160 epoch, lr 0.01, loss bce;
- cả hai: imgsz 1024, batch 4 × tích luỹ 4.

Train bị ngắt thì chạy tiếp bằng `--resume comic-text-detector/data/unet_last.ckpt`
(hoặc `db_last.ckpt`).

## 4. Nhãn mask / dòng (`build_labels.py`)
Manga109 chỉ có box. Mask và dòng chữ được suy ra **không cần model nào**:
- **Mask:** Otsu trong box chữ, tự đảo khi chữ sáng trên nền tối, bỏ viền bóng thoại lọt vào.
- **Dòng:** chiếu mực theo trục để tách từng cột (chữ dọc) hoặc dòng (chữ ngang); bỏ furigana;
  chia đôi những cột dính nhau.
- **SFX:** `--sfx skip` (mặc định, giống model cũ: không khoanh SFX), `--sfx mask`, hoặc `--sfx mask+box`.
  Truyền qua biến môi trường, ví dụ `LABEL_ARGS="--sfx mask"`.

Nhãn này kém sạch hơn nhãn do model cũ sinh: vài cột bị kéo dài khi vướng góc bóng thoại,
và chữ trắng trên nền ảnh phức tạp có thể sai. Đó là cái giá để model mới hoàn toàn độc lập.
Nên mở vài chục ảnh trong `data/m109/masks` và `data/m109/lines` để kiểm tra trước khi train dài.

## 5. Thời gian ước tính (1 GPU RTX 3060–4090, ~20 nghìn trang đơn)
| Bước | Thời gian |
|---|---|
| Nhãn | 10–20 phút (CPU) |
| YOLOv5, 100 epoch | 5–12 giờ |
| UNet, 120 epoch | 10–20 giờ |
| DBNet, 160 epoch | 15–30 giờ |

Muốn nhanh hơn thì giảm epoch:
```bash
YOLO_EPOCHS=60 SEG_ARGS="--epochs 60" DB_ARGS="--epochs 80" ./run_all.sh ...
```
Hết VRAM: `YOLO_BATCH=8`, và `--batch 2 --accum 8` cho seg/db.

## 6. Đã chạy thử (1 truyện, CPU, mỗi bước 2–3 epoch)
Chỉ để xác nhận toàn bộ chuỗi chạy đúng với code gốc. Với vài trăm ảnh và vài epoch,
model mới chưa dùng được — đó là điều bình thường khi train từ đầu.

## Lưu ý
- Lớp YOLO giữ `['eng', 'ja']` như model cũ để tương thích với `inference.py` và các app dùng nó.
  Chữ Manga109 gán lớp `ja`. Truyện tiếng Anh dùng `build_labels.py --text-class 0`
  (khi train trên dữ liệu chỉ có tiếng Anh).
- Giấy phép: code gốc theo GPL-3.0; Manga109 chỉ dùng cho học thuật.
  YOLOv5 v7.0 theo GPL-3.0, các bản mới hơn theo AGPL-3.0.
