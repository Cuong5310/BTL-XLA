# BTL-XLA: Phân tích và so sánh histogram của ảnh màu

> Tính histogram các kênh màu RGB hoặc HSV; xây dựng phép đo khoảng cách giữa hai histogram; kết hợp xếp hạng ảnh theo độ tương đồng và so sánh với kết quả dựa trên khoảng cách Euclidean giữa vector đặc trưng

## 1. Cấu trúc thư mục & Tác dụng các file

```text
BTL-XLA/
├── dataset/                 # Chứa tập dữ liệu ảnh đầu vào (mỗi thư mục con là một nhãn/lớp ảnh)
├── outputs/                 # Tự động tạo khi chạy chương trình, lưu file báo cáo CSV và ảnh minh họa kết quả
├── src/                     # Chứa toàn bộ mã nguồn xử lý chia theo từng chức năng
│   ├── __init__.py          # File đánh dấu thư mục src là một Python package để main.py có thể import
│   ├── io_utils.py          # Đọc ảnh từ ổ đĩa, nạp toàn bộ tập dữ liệu và nhãn tương ứng từ thư mục dataset/
│   ├── color_space.py       # Chuyển đổi không gian màu của ảnh (từ RGB sang HSV)
│   ├── histogram.py         # Tính toán và chuẩn hóa biểu đồ phân bố màu sắc (Color Histogram)
│   ├── features.py          # Trích xuất các vector đặc trưng màu sắc của ảnh (Color Histogram, Color Moments)
│   ├── distances.py         # Cài đặt các hàm đo khoảng cách giữa 2 vector đặc trưng (Euclidean, Bhattacharyya,...)
│   ├── ranking.py           # Tạo CSDL đặc trưng, tìm Top-K ảnh giống nhất và đánh giá độ chính xác (Precision@K)
│   └── visualizer.py        # Vẽ biểu đồ histogram, biểu đồ so sánh phương pháp và hiển thị lưới ảnh kết quả Top-K
├── main.py                  # File thực thi chính: chạy toàn bộ quy trình đánh giá, xuất báo cáo CSV và ảnh kết quả
└── README.md                # Tài liệu hướng dẫn cài đặt và mô tả dự án
```

## 2. Hướng dẫn cài đặt môi trường & Thư viện

Yêu cầu máy đã cài **Python 3.10+**.

### Bước 1: Tải mã nguồn về máy
```bash
git clone https://github.com/Cuong5310/BTL-XLA.git
cd BTL-XLA
```

### Bước 2: Tạo và kích hoạt môi trường ảo (`venv`)
Trên **Windows (PowerShell)**:
```powershell
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\venv\Scripts\Activate.ps1
```
*(Trên macOS/Linux: `python3 -m venv venv && source venv/bin/activate`)*

### Bước 3: Cài đặt các thư viện cần thiết
Chạy lệnh sau trong Terminal (khi đã kích hoạt `venv`):
```bash
pip install numpy pillow matplotlib
```
Trong đó (các thuật toán cốt lõi như chuyển hệ màu RGB→HSV, tính Histogram, Color Moments và đo khoảng cách đều được **tự cài đặt thủ công**, không dùng hàm xử lý ảnh có sẵn):
- `numpy`: Lưu trữ mảng pixel và thực hiện các phép toán số học cơ bản trên ma trận/vector.
- `pillow`: Chỉ dùng để đọc file ảnh từ ổ đĩa và chuyển thành mảng dữ liệu RGB.
- `matplotlib`: Chỉ dùng để vẽ biểu đồ và xuất hình ảnh minh họa kết quả.

## 3. Cách chạy chương trình
Đảm bảo đã đặt ảnh vào thư mục `dataset/` và kích hoạt `(venv)`, sau đó chạy:
```bash
python main.py
```
Kết quả báo cáo (`.csv`) và các ảnh minh họa Top-5 sẽ được xuất vào thư mục `outputs/`.