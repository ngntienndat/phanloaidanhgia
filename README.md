# Phân loại đánh giá sản phẩm: khen, chê, trung tính

Mô hình [ViSoBERT](https://huggingface.co/uitnlp/visobert) được huấn luyện thêm bằng Hugging Face Transformers trên hàng chục nghìn đánh giá tiếng Việt, kèm trang web demo. Có hai bản: 2 nhãn (khen/chê) và 3 nhãn (thêm trung tính).

## Chạy trang web

```powershell
cd D:\phan-loai-danh-gia
.venv\Scripts\python app.py              # bản 3 nhãn
.venv\Scripts\python app.py --so_nhan 2  # bản 2 nhãn
```

Mở http://127.0.0.1:7860. Nhấn Ctrl+C để tắt.

## Làm lại từ đầu

```powershell
uv venv --python 3.12 .venv
uv pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
uv pip install -r requirements.txt

# Bản 2 nhãn
.venv\Scripts\python chuan_bi_du_lieu.py
.venv\Scripts\python moc_so_sanh.py
.venv\Scripts\python huan_luyen.py

# Bản 3 nhãn
.venv\Scripts\python chuan_bi_du_lieu.py --so_nhan 3
.venv\Scripts\python moc_so_sanh.py --so_nhan 3
.venv\Scripts\python huan_luyen.py --so_nhan 3 --can_bang
```

Huấn luyện mỗi bản mất khoảng 5 phút trên RTX 3060.

## Chấm lại bằng nhãn người gán

Số sao không phải lúc nào cũng khớp nội dung, nên có sẵn 300 câu để người đọc gán nhãn lại.

```powershell
.venv\Scripts\python gan_nhan.py          # mở http://127.0.0.1:7861 và bấm nhãn cho từng câu
.venv\Scripts\python cham_theo_nguoi.py   # chấm số sao và các mô hình theo nhãn vừa gán
```

- Các mô hình chưa từng thấy 300 câu này. Một nửa là câu 3 sao; điểm được tính trọng số để bù lại.
- Khoảng hai phần ba số câu đến từ Thế Giới Di Động.
- Không dùng 300 câu này để huấn luyện, nếu không điểm sẽ cao giả tạo.

## Các tệp

| Tệp | Việc |
|---|---|
| `chuan_bi_du_lieu.py` | Tải dữ liệu, gán nhãn, lọc trùng, chia tập |
| `tach_tu.py` | Dựng tokenizer đúng cho ViSoBERT |
| `cau_hinh.py` | Tên nhãn và thư mục của hai bản |
| `moc_so_sanh.py` | Mốc so sánh TF-IDF + hồi quy logistic |
| `huan_luyen.py` | Huấn luyện và chấm điểm |
| `app.py` | Trang web demo |
| `loc_nhieu.py` | Lọc nhãn nhiễu trong câu 3 sao |
| `chon_cau.py` | Chọn 300 câu cần gán nhãn (đã chạy, không ghi đè) |
| `gan_nhan.py` | Trang web gán nhãn |
| `cham_theo_nguoi.py` | Chấm theo nhãn người gán |
| `nhan_nguoi/cau.csv` | 300 câu và nhãn bạn gán, nên sao lưu |
| `mo_hinh/`, `mo_hinh_3_nhan/` | Mô hình 2 nhãn và 3 nhãn |
| `ket_qua.json` trong mỗi thư mục mô hình | Điểm số chi tiết, ma trận nhầm lẫn |
| `cau_sai_*.csv` trong mỗi thư mục mô hình | Các câu mô hình đoán khác nhãn |

## Dữ liệu

[vietnamese-electronics-product-reviews](https://huggingface.co/datasets/p-storm/vietnamese-electronics-product-reviews) (Phan Việt Bảo, Ngô Văn Phương, Vũ Thanh Cương, 2026; giấy phép Apache 2.0).

- 1-2 sao là chê, 4-5 sao là khen. Đánh giá 3 sao bị bỏ ở bản 2 nhãn và là trung tính ở bản 3 nhãn.
- Mỗi câu chỉ nằm trong một tập. Chia 80/10/10 cho Điện Máy Xanh, Tiki và Shopee.
- Thế Giới Di Động không dùng để học, chỉ để thử trên nguồn mới.

## Kết quả bản 2 nhãn

| Tập kiểm tra | Phương pháp | Accuracy | Macro-F1 |
|---|---|---:|---:|
| Cùng nguồn (6.629 câu) | TF-IDF + hồi quy logistic | 92,0% | 91,4% |
| | **ViSoBERT** | **94,1%** | **93,6%** |
| Thế Giới Di Động (5.716 câu) | TF-IDF + hồi quy logistic | 85,4% | 85,0% |
| | **ViSoBERT** | **92,2%** | **91,7%** |

## Kết quả bản 3 nhãn

| Tập kiểm tra | Phương pháp | Accuracy | Macro-F1 | F1 chê | F1 trung tính | F1 khen |
|---|---|---:|---:|---:|---:|---:|
| Cùng nguồn (7.730 câu) | TF-IDF + hồi quy logistic | 76,8% | 68,1% | 77,0% | 39,6% | 87,9% |
| | ViSoBERT, không tăng trọng số | 82,1% | 71,3% | 82,7% | 40,0% | 91,2% |
| | **ViSoBERT, có tăng trọng số** | 79,0% | **72,2%** | 80,6% | **46,8%** | 89,4% |
| Thế Giới Di Động (7.044 câu) | TF-IDF + hồi quy logistic | 70,1% | 64,7% | 71,6% | 41,3% | 81,1% |
| | ViSoBERT, không tăng trọng số | 77,0% | 68,8% | 78,7% | 40,6% | 87,0% |
| | **ViSoBERT, có tăng trọng số** | 73,5% | **70,4%** | 78,0% | **50,0%** | 83,1% |

Bản có tăng trọng số được chọn theo macro-F1 trên tập validation (72,7% so với 70,3%). Đổi lại, accuracy thấp hơn vì mô hình gán trung tính nhiều hơn.

Trang web nhắc người dùng tự đọc lại khi độ tin cậy dưới 80%. Trên validation của bản 3 nhãn, các câu từ 80% trở lên đúng 92%, còn 33% số câu nằm dưới ngưỡng chỉ đúng 54%.

### Bản ứng viên đã lọc nhiễu (chưa dùng chính thức)

Bản 2 nhãn chưa từng học câu 3 sao, nên được dùng để soi 8.861 câu 3 sao trong tập học: 3.041 câu gần như chắc chắn là chê được đổi nhãn, 1.164 câu gần như chắc chắn là khen được bỏ ra. Các tập kiểm tra giữ nguyên nhãn theo số sao.

| Tập kiểm tra | Bản | Accuracy | Macro-F1 | F1 chê | F1 trung tính | F1 khen |
|---|---|---:|---:|---:|---:|---:|
| Cùng nguồn | đang dùng | 79,0% | **72,2%** | 80,6% | **46,8%** | 89,4% |
| | đã lọc nhiễu | **80,9%** | 71,1% | **82,5%** | 40,3% | **90,6%** |
| Thế Giới Di Động | đang dùng | 73,5% | **70,4%** | 78,0% | **50,0%** | 83,1% |
| | đã lọc nhiễu | **74,7%** | 68,9% | **78,2%** | 43,6% | **85,0%** |

F1 trung tính giảm là điều phải xảy ra khi vẫn chấm theo số sao, vì bản này được dạy rằng nhiều câu 3 sao là chê. Muốn biết bản nào đúng hơn cần nhãn người gán (xem phần trên).

```powershell
.venv\Scripts\python loc_nhieu.py
.venv\Scripts\python huan_luyen.py --loc_nhieu
.venv\Scripts\python app.py --thu_muc mo_hinh_3_nhan_loc
```

## Hạn chế

- Nhãn trung tính yếu: trong các câu bị đoán là trung tính ở tập cùng nguồn, chỉ khoảng 39% thật sự là 3 sao. Nhiều đánh giá 3 sao có nội dung chê hoặc khen rõ ràng.
- Nhãn lấy từ số sao nên có nhiễu: có người viết "Sản phẩm tốt lắm ạ" nhưng cho 1 sao.
- Mô hình đôi khi hiểu sai ý chê ngắn, ví dụ "Pin tuộc rất nhanh" bị đoán là khen.
- Bản 2 nhãn luôn chọn khen hoặc chê, kể cả với câu hỏi hay câu trung tính. Cả hai bản có thể rất tự tin khi sai.
- Dữ liệu là hàng điện tử, gia dụng. Muốn dùng cho ngành khác nên kiểm tra thêm bằng dữ liệu của ngành đó.
