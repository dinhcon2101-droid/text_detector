# comictextdetector_new: phát hiện chữ trên trang truyện

`comictextdetector_new.pt.onnx` là model tìm khung chữ, mask chữ và dòng chữ trên trang truyện tranh.
Tôi huấn luyện lại từ đầu bằng mã của [dmMaze/comic-text-detector][ctd] [1], trên Manga109 với nhãn bản v2026 [2].
Kiến trúc và định dạng đầu ra giữ nguyên, nên model mới thay trực tiếp được cho `comictextdetector.pt.onnx` của dự án gốc
(README này gọi là **model cũ**).

Repository chỉ có mã, notebook và kết quả. **Không có model, ảnh truyện hay dữ liệu Manga109** (xem [Giấy phép](#giấy-phép)).

## Vì sao không dùng luôn model cũ

**1. Model cũ gộp nhiều bóng thoại vào một khung.** Để dịch truyện, mỗi bóng thoại phải là một khung riêng.
Nếu hai bóng bị gộp, OCR sẽ nối hai câu thành một và bản dịch sai theo.
Bài báo Manga109-v2026 [2] chỉ ra đúng lỗi này trong nhãn Manga109 cũ: khoảng 14.900 nhãn bị ảnh hưởng vì nhiều bóng thoại dính liền
chung một khung (xem [loại 5](#loại-5-nhiều-bóng-thoại-chung-một-khung)). Model cũ ra đời trước bản nhãn này (bản phát hành beta-0.2.1, 07/2021) và dùng ảnh Manga109-s cho 1/3 dữ liệu.

Tôi đo riêng lỗi này trên 150 trang của tập test, ở những chỗ một khung nhãn 2021 được v2026 tách thành nhiều khung:

| | Model cũ | Model mới |
|---|---|---|
| Nhóm bóng thoại được tách đúng | 16/215 (7,4%) | **211/215 (98,1%)** |
| Nhóm bóng thoại bị gộp chung khung | 194/215 (90,2%) | **1/215 (0,5%)** |
| Khung chữ v2026 mới bổ sung, model tìm thấy | 24/34 | 25/34 |

Số đầy đủ nằm trong [results/do_loi_gop_khung.txt](results/do_loi_gop_khung.txt). Với chữ bị thiếu nhãn, hai model gần như ngang nhau.

**2. Mask của model cũ lan ra ngoài chữ.** Mask quyết định vùng bị xóa trước khi chèn bản dịch.
Trên tập test, 20,6% pixel mask của model cũ nằm ngoài mọi khung chữ, nên tóc, tay hoặc nền vẽ có thể bị xóa nhầm. Ở model mới là 1,9%.

**3. Không thể sửa model cũ từ dữ liệu của nó.** Dữ liệu gồm khoảng 13 nghìn ảnh: 1/3 Manga109-s, 1/3 truyện từ Digital Comic Museum, 1/3 ảnh tổng hợp.
Nhãn dòng và mask do model khác sinh ra. Tác giả gốc nói rõ không thể công bố tập này và phần lớn dữ liệu chưa sạch [1].
Model mới dùng một bộ dữ liệu xin được quyền truy cập, với cách chia tập cố định và có thể chạy lại.

**4. Không tinh chỉnh (fine-tune) từ model cũ**, vì như vậy lỗi gộp khung có thể được mang theo, và model cũ có thể đã thấy một số truyện trong tập test.

Model mới không tốt hơn ở mọi mặt: nó **bỏ sót nhiều hơn**, rõ nhất là chữ trắng trên nền đen. Xem [Hạn chế](#hạn-chế).

## Các lỗi nhãn của Manga109 theo bài báo [2]

Model phát hiện chữ học cách vẽ khung từ nhãn, nên nhãn sai kiểu nào thì model dễ sai theo kiểu đó.
Phần này tóm tắt bài báo *Manga109-v2026* (Baek và cộng sự, 2026), rồi nêu từng lỗi liên quan thế nào đến model này.
Hình minh họa nằm ở Figure 1 đến 6 của [bài báo](https://arxiv.org/abs/2605.21182v2); ở đây không đăng lại.

**Cách nhóm tác giả tìm lỗi.** Họ chạy một hệ thống OCR thương mại của Mantra Inc. trên Manga109 rồi so kết quả với nhãn cũ.
OCR không được coi là đáp án đúng: nó chỉ ra chỗ khác biệt để kiểm tra tiếp, và việc sửa có bốn tác giả xác minh bằng tay.
Tổng cộng khoảng 29.000 nhãn được sửa, bằng 19,6% trong 147.887 nhãn chữ.

| Loại | Lỗi | Số nhãn | Ảnh hưởng đến phát hiện chữ |
|---|---|---|---|
| 1 | Chép sai nội dung chữ | 9.200 | Không |
| 2 | Khung quá lớn | 50 | Có |
| 3 | Thiếu nhãn | 800 | Có |
| 4 | Lời thoại chồng lên chữ hiệu ứng | 4.300 | Một phần |
| 5 | Nhiều bóng thoại chung một khung | 14.900 | Có, nhiều nhất |

### Loại 1: Chép sai nội dung chữ

- **Lỗi:** nội dung chữ ghi trong nhãn khác với chữ thật trên trang.
- **Cách sửa:** GPT-5 và Gemini 3 Flash cùng chọn giữa nhãn cũ và kết quả OCR. Hai model đồng ý ở 15.359 trường hợp:
  7.156 nhãn được sửa, 8.203 nhãn giữ nguyên. Còn 2.051 trường hợp bất đồng do các tác giả tự kiểm tra. Tổng số nhãn được sửa là 9.207.
- **Với model này:** không ảnh hưởng, vì model chỉ học vị trí chữ. Lỗi này quan trọng khi huấn luyện OCR.

### Loại 2: Khung quá lớn

- **Lỗi:** một khung phủ vùng quá rộng, chứa cả khối chữ khác hoặc hình vẽ.
- **Cách sửa:** tìm các khung chồng lên vùng chữ khác, kiểm tra bằng tay, rồi chia thành khung nhỏ sát từng khối chữ.
- **Với model này:** khung rộng dạy model lấy cả nền vẽ. Mask và dòng cũng bị ảnh hưởng, vì nhãn của chúng được sinh từ bên trong khung chữ.

### Loại 3: Thiếu nhãn

- **Lỗi:** trên trang có chữ nhưng không có nhãn, thường là đoạn rất ngắn như "!" hoặc "…".
- **Cách sửa:** đối chiếu với OCR, xác minh bằng tay, rồi thêm khung và nội dung.
- **Với model này:** chữ không có nhãn bị tính là nền, nên model học cách bỏ qua nó.
- **Kết quả đo:** model mới tìm thấy 25/34 khung được bổ sung, model cũ 24/34. Chưa thấy cải thiện rõ, và mẫu này nhỏ.

### Loại 4: Lời thoại chồng lên chữ hiệu ứng

- **Lỗi:** nhãn chữ hiệu ứng được thêm năm 2022 [9], và có chỗ chồng lên khung lời thoại đã có.
  Khi đó chữ hiệu ứng có thể bị xử lý như lời thoại, làm bản dịch thiếu tự nhiên.
- **Cách sửa:** giữ nhãn chữ hiệu ứng, cắt phần chồng nhau ra khỏi khung lời thoại.
- **Với model này:** khung lời thoại sạch hơn. Chữ hiệu ứng được coi là nền khi huấn luyện, nên model hầu như không đánh dấu loại chữ này.
  Tôi chưa đo riêng lỗi này.

### Loại 5: Nhiều bóng thoại chung một khung

- **Lỗi:** các bóng thoại dính liền nhau được vẽ chung một khung. Theo bài báo, cách này từng chấp nhận được,
  nhưng không còn hợp với OCR hiện nay, vốn thường tách từng bóng. OCR tách đúng vẫn có thể bị chấm là sai.
- **Cách sửa:** tìm khung nhãn chồng lên nhiều khung OCR, xác minh bằng tay, rồi chia theo từng bóng thoại.
- **Với model này:** đây là lỗi phổ biến nhất và là lý do chính để huấn luyện lại. Học từ nhãn cũ, model được dạy phải gộp.
- **Kết quả đo:** model mới tách đúng 211/215 nhóm, model cũ 16/215.

### Nhãn mới thay đổi kết quả chấm thế nào

Nhóm tác giả chấm **cùng một kết quả OCR** bằng hai bản nhãn (đơn vị %):

| Nhãn dùng để chấm | Precision | Recall | H-mean |
|---|---|---|---|
| Manga109 cũ | 46,5 | 50,6 | 48,5 |
| Manga109-v2026 | 63,4 | 62,4 | 62,9 |

H-mean tăng 14,4 điểm dù OCR không đổi, tức là nhãn cũ đã chấm thấp hơn thực tế. Đây là điểm của OCR trong bài báo, không phải của model này.

### Giới hạn khi đối chiếu với phép đo ở đây

- Phép đo của tôi dựa trên vị trí khung, không dựa trên phân loại của bài báo. Nhóm "khung gộp" có thể lẫn loại 2 với loại 5,
  còn "khung bổ sung" chỉ gần tương ứng với loại 3.
- Vì vậy số đếm của tôi ở phần [Khác biệt khi huấn luyện](#khác-biệt-khi-huấn-luyện) không trùng với số của bài báo.
- Nhãn v2026 chỉ sửa dữ liệu. Kiến trúc của model không thay đổi.

## Kết quả

![Tỉ lệ lỗi của hai model trên tập test](results/ti_le_loi.svg)

Tập test gồm 1.650 trang của 8 truyện không dùng để huấn luyện model mới.

| | Model cũ | Model mới | Tốt hơn khi |
|---|---|---|---|
| Khung: precision | 0,835 | **0,908** | cao |
| Khung: recall | **0,931** | 0,919 | cao |
| Khung: F1 | 0,880 | **0,913** | cao |
| Pixel mask nằm ngoài khung chữ | 0,206 | **0,019** | thấp |
| Khối chữ có mask | **0,993** | 0,958 | cao |
| Dòng nằm ngoài khung chữ | 0,090 | **0,010** | thấp |
| Khối chữ có dòng | **0,974** | 0,952 | cao |

**Cần đọc cẩn thận:**

- Model mới học đúng kiểu vẽ khung của bộ nhãn dùng để chấm, nên có lợi thế. Điều này đúng cho cả bảng đo lỗi gộp khung ở trên.
- Ngược lại, model cũ có thể đã thấy một số truyện trong tập test.
- Mask và dòng không có nhãn người vẽ. Điểm của chúng chỉ cho biết có nằm trong khung chữ hay không.

Điểm trên tập val ở từng giai đoạn:

| Phần | Epoch (mã gốc) | Precision | Recall | F1 |
|---|---|---|---|---|
| Khung chữ, YOLOv5s | 50 (khoảng 100) | 0,965 | 0,947 | 0,956 |
| Mask, UNet | 30 (120) | 0,903 | 0,843 | 0,872 |
| Dòng chữ, DBNet | 40 (160) | 0,860 | 0,886 | 0,873 |

Với phần khung chữ, mAP50 là 0,985 và mAP50-95 là 0,862. Số gốc nằm trong [results/ket_qua_goc.txt](results/ket_qua_goc.txt).

## Model hoạt động thế nào

Đầu vào là ảnh RGB 1024 × 1024, giữ tỉ lệ, phần thừa bên phải và bên dưới tô đen, giá trị 0 đến 1.

| Đầu ra | Nội dung | Kiến trúc |
|---|---|---|
| `blk` | Khung khối chữ | YOLOv5s [3] |
| `seg` | Mask chữ theo từng pixel | UNet [4] |
| `det` | Dòng hoặc cột chữ | DBNet [5] |

## Khác biệt khi huấn luyện

| | Model cũ [1] | Model mới |
|---|---|---|
| Dữ liệu | Khoảng 13 nghìn ảnh từ ba nguồn | Manga109: 93 truyện train, 8 val, 8 test |
| Nhãn khung | Không nêu bản nhãn | Manga109-v2026, 159.598 khung (bản 2021: 147.887) |
| Nhãn mask và dòng | Do model khác sinh ra | Xử lý ảnh trong khung chữ thật, không dùng model |
| Trọng số ban đầu | Không nêu | Khung: `yolov5s.pt` (ảnh đời thực). Mask và dòng: ngẫu nhiên |

Các tập cùng một bộ truyện luôn nằm cùng một phía khi chia. Trang đôi được cắt thành hai trang đơn.
Huấn luyện trên Google Colab, GPU L4; riêng phần khung chữ mất 5,58 giờ.

So hai bản nhãn trên cả 109 truyện: 12.258 khung của bản 2021 được tách thành 25.278 khung trong v2026,
và 1.288 khung là chữ trước đó chưa có nhãn. Đây là số tôi đếm bằng cách so vị trí khung, không phải số của bài báo.

## Chạy lại

Bạn cần tự xin quyền truy cập [Manga109][m109]. Hướng dẫn đầy đủ nằm trong [code/ctd-scratch/README.md](code/ctd-scratch/README.md).

- **Google Colab:** nén thư mục `code/ctd-scratch` thành `ctd-scratch.zip`, rồi làm theo [notebook/train_colab.ipynb](notebook/train_colab.ipynb).
- **Máy riêng** (Linux, GPU từ 8 GB):

```bash
cd code/ctd-scratch
./setup.sh                          # tải mã gốc, YOLOv5 v7.0, yolov5s.pt và model cũ để so sánh
./run_all.sh /đường/dẫn/Manga109
```

Đo riêng lỗi gộp khung (cần `numpy`, `opencv-python`, `onnxruntime`):

```bash
python code/danh_gia_nhan_v2026.py --root /đường/dẫn/Manga109 --test results/splits/test.txt --model model.onnx --pages 150
```

## Hạn chế

- **Chữ trắng trên nền đen:** hay bị bỏ sót, hoặc mask chỉ phủ một phần. Đây là điểm yếu lớn nhất so với model cũ.
- **Chữ hiệu ứng:** không được đưa vào huấn luyện, nên hầu như không được phát hiện.
- **Số epoch:** ngắn hơn nhiều so với mã gốc. Mask đạt F1 cao nhất đúng ở epoch cuối, nên huấn luyện thêm có thể còn tăng.
- **Ngôn ngữ:** chỉ huấn luyện trên truyện tiếng Nhật.

## Nội dung repository

| Đường dẫn | Nội dung |
|---|---|
| `code/ctd-scratch/` | Chuẩn bị dữ liệu, huấn luyện, xuất ONNX, so sánh |
| `code/danh_gia_nhan_v2026.py` | Đo riêng lỗi gộp khung và khung bị thiếu |
| `notebook/train_colab.ipynb` | Notebook huấn luyện |
| `notebook/train_colab_done.ipynb` | Notebook đã chạy, đã lược thanh tiến độ và cảnh báo lặp lại |
| `results/` | Số gốc, biểu đồ, danh sách truyện train/val/test |
| `CITATIONS.bib` | Trích dẫn dạng BibTeX |

## Giấy phép

Mã trong repository theo [GPL-3.0](LICENSE), cùng giấy phép với comic-text-detector và YOLOv5 v7.0 mà nó vá và gọi tới.

Manga109 chỉ dùng cho mục đích học thuật và không được chuyển cho bên thứ ba. Vì vậy ở đây không có ảnh, nhãn,
hay trọng số học từ dữ liệu đó. Tác giả đã xin quyền truy cập bộ dữ liệu tại [hal-utokyo/Manga109][m109].

## Nguồn và trích dẫn

BibTeX của các bài báo và phần mềm nằm trong [CITATIONS.bib](CITATIONS.bib).

**Dùng trực tiếp**

1. dmMaze. *comic-text-detector*. GPL-3.0. <https://github.com/dmMaze/comic-text-detector>. Kiến trúc, mã huấn luyện, và mô tả dữ liệu của model cũ.
2. J. Baek, A. Miyai, S. Onohara, H. Ikuta, K. Aizawa. *Manga109-v2026: Revisiting Manga109 Annotations for Modern Manga Understanding*. Culture × AI Workshop, ICML 2026. arXiv:2605.21182v2. <https://arxiv.org/abs/2605.21182v2>
3. G. Jocher. *YOLOv5 by Ultralytics*, v7.0, 2022. GPL-3.0 (các bản mới hơn: AGPL-3.0). <https://doi.org/10.5281/zenodo.3908559>
4. O. Ronneberger, P. Fischer, T. Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI 2015. <https://doi.org/10.1007/978-3-319-24574-4_28>
5. M. Liao, Z. Wan, C. Yao, K. Chen, X. Bai. *Real-Time Scene Text Detection with Differentiable Binarization*. AAAI 2020. <https://doi.org/10.1609/aaai.v34i07.6812>
6. zyddnys. *manga-image-translator*. GPL-3.0. <https://github.com/zyddnys/manga-image-translator>. Nơi phát hành model cũ ([beta-0.2.1](https://github.com/zyddnys/manga-image-translator/releases/tag/beta-0.2.1)).

**Bộ dữ liệu Manga109**

7. Y. Matsui và cộng sự. *Sketch-based Manga Retrieval using Manga109 Dataset*. Multimedia Tools and Applications 76(20), 2017. <https://doi.org/10.1007/s11042-016-4020-z>
8. K. Aizawa và cộng sự. *Building a Manga Dataset "Manga109" with Annotations for Multimedia Applications*. IEEE MultiMedia 27(2), 2020. <https://doi.org/10.1109/MMUL.2020.2987895>
9. J. Baek, Y. Matsui, K. Aizawa. *COO: Comic Onomatopoeia Dataset for Recognizing Arbitrary or Truncated Texts*. ECCV 2022. <https://doi.org/10.1007/978-3-031-19815-1_16>. Nhãn chữ hiệu ứng, được đọc khi chuẩn bị dữ liệu nhưng không dùng để huấn luyện.

**Được model cũ sử dụng, theo README của dự án gốc**

10. J. Del Gobbo, R. Matuk Herrera. *Unconstrained Text Detection in Manga: A New Dataset and Baseline*. ECCV 2020 Workshops. <https://doi.org/10.1007/978-3-030-67070-2_38>. [Mã nguồn](https://github.com/juvian/Manga-Text-Segmentation)
11. WenmuZhou. *DBNet.pytorch*. Apache-2.0. <https://github.com/WenmuZhou/DBNet.pytorch>

[ctd]: https://github.com/dmMaze/comic-text-detector
[m109]: https://huggingface.co/datasets/hal-utokyo/Manga109
