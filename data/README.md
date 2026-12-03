# Dữ liệu ShapeSort

Ảnh và nhãn được tạo bằng [mã sinh tổng hợp](../src/dataset.py) của bài này. Mỗi ảnh 112 × 112 px chứa một thẻ tròn, vuông hoặc tam giác. Mỗi nguồn tương ứng với một phiên mô phỏng có seed, màu thẻ, màu nền, vân và biên độ ánh sáng riêng. Trong phiên, chương trình thay đổi vị trí, kích thước, góc xoay, độ mờ, nhiễu và mức che khuất.

| Tập | Phiên | Ảnh | Ảnh mỗi lớp |
| --- | ---: | ---: | ---: |
| Train | 10 | 540 | 180 |
| Validation | 4 | 144 | 48 |
| Test | 4 | 72 | 24 |
| Tổng | 18 | 756 | 252 |

[manifest.csv](manifest.csv) ghi đường dẫn ảnh tương đối với `data/`, lớp, phiên, tập và seed ảnh. Nhãn là hình được vẽ và được ghi ngay lúc sinh ảnh. Các phiên được gán cố định vào tập trước khi sinh biến thể. Kiểm tra tại checkpoint dữ liệu xác nhận cả 756 tệp JPEG có SHA-256 riêng và mỗi phiên chỉ xuất hiện trong một tập.

Đã rà trực quan cả 72 nhãn test bằng bốn bảng ảnh có nhãn. Giữ các ảnh mờ hoặc bị che vẫn nhận ra hình gốc để phép đo phản ánh các ca khó theo thiết kế. Không cần sửa nhãn sau khi rà. [Bảng soát nhãn test](../docs/label-audit/test/)

Toàn bộ ảnh được sinh bằng code cho bài lab, không tải ảnh hay nhãn của bên thứ ba. Có thể sử dụng, sao chép, chỉnh sửa và phân phối lại ảnh tổng hợp cùng nhãn đi kèm. Dữ liệu không chứa người, thông tin nhận dạng hay ảnh chụp từ camera.
