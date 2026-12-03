# ShapeSort · Kiểm kê thẻ hình học

## 1. Ý tưởng

ShapeSort giúp giáo viên hoặc trợ giảng kiểm kê thẻ tròn, vuông và tam giác trước khi phát bộ học cụ. Người dùng chọn một lô ảnh, mỗi ảnh chứa một thẻ gần giữa khung. App cộng các thẻ đủ tin cậy theo loại và đánh dấu các ảnh cần rà thủ công.

Mục tiêu trên lô ảnh chưa thấy là **độ chính xác của lượt tự đếm ≥ 90%** và **tỷ lệ ảnh được tự đếm ≥ 70%**. Chỉ số thứ nhất đo tỷ lệ thẻ vào đúng nhóm trong số đã tự đếm. Chỉ số thứ hai cho biết lượng ảnh app xử lý được mà không cần người dùng rà.

## 2. Dữ liệu (data card)

Bộ dữ liệu gồm **756 ảnh JPEG 112 × 112 px từ 18 phiên mô phỏng**. Mỗi phiên có seed, bảng màu, vân nền và ánh sáng riêng. Ảnh trong cùng phiên thay đổi vị trí, kích thước, góc xoay, nhiễu, độ mờ và che khuất. Nhãn được ghi theo hình mà chương trình vẽ.

| Tập | Số phiên | Số ảnh | Số ảnh mỗi lớp |
| --- | ---: | ---: | ---: |
| Train | 10 | 540 | 180 |
| Validation | 4 | 144 | 48 |
| Test | 4 | 72 | 24 |

Phiên được gán vào một tập trước khi tạo ảnh, nên các biến thể của cùng phiên đi cùng nhau. Đã kiểm tra 756 ảnh có SHA-256 riêng, xem mẫu với nhãn vẽ bên dưới trên validation và rà lần lượt cả 72 ảnh test trước khi đo. Tất cả nhãn test khớp với hình gốc, kể cả các ca bị che một cạnh hoặc tương phản thấp. [Danh sách chia tập](data/manifest.csv) · [Bảng nhãn validation](docs/label-audit/val/) · [Bảng nhãn test](docs/label-audit/test/)

Ảnh và nhãn do mã của bài lab sinh. Bộ dữ liệu không sử dụng ảnh tải về, ảnh người hoặc thông tin nhận dạng. Có thể dùng, sao chép, chỉnh sửa và phân phối lại ảnh và nhãn. [Data card và quyền sử dụng](data/README.md) · [Mã sinh ảnh](src/dataset.py)

## 3. Model và train

Bài toán là phân loại ba lớp. Mô hình nhận histogram hướng gradient (HOG) từ ảnh xám 48 × 48 px. HOG mô tả hướng của biên, giúp phân biệt đường cong của thẻ tròn và các cạnh của thẻ vuông hoặc tam giác. Phiên bản so sánh dùng pixel xám 24 × 24 px chuẩn hóa theo ảnh. Cả hai cùng dùng MLP một lớp ẩn 64 nút ReLU và học tham số từ đầu bằng cross-entropy với SGD theo lô 48 ảnh trong 60 epoch. Biến thể ảnh đã được sinh trong từng phiên trước khi train.

Huấn luyện trên CPU Windows bằng Python 3.12.10, NumPy, seed 24018. Lượt train chốt mất khoảng 3,3 giây cho cả hai phương án, gồm đọc ảnh train/validation, tính đặc trưng, huấn luyện và lưu kết quả. Checkpoint của mỗi phương án được chọn theo accuracy validation cao nhất, dùng loss validation thấp hơn để phân xử khi hòa. [Mã huấn luyện](src/train.py) · [Log từng epoch](docs/train-log.csv)

Với các cấu hình đạt cả hai mục tiêu validation, ngưỡng được chọn để ưu tiên độ chính xác của lượt tự đếm, sau đó mới xét tỷ lệ tự đếm. Chốt **HOG, epoch 60, ngưỡng 0,80** với 129/130 ảnh tự đếm đúng và 130/144 ảnh được tự đếm trên validation. Cấu hình được lưu trước khi đo test. Bản ghi giữ SHA-256 của weights, ngưỡng và manifest. Hai tệp văn bản dùng cùng cách tính checksum cho xuống dòng trên Windows và Linux. [Log thử ngưỡng](docs/val-thresholds.csv) · [Cấu hình đã chốt](models/selection.json) · [Weights](models/final.npz) · [Ngưỡng](models/conf.txt)

## 4. Đo trung thực

Kết quả test: Accuracy = 0.944444

Đo checkpoint HOG đã chốt trên 72 ảnh từ 4 phiên test riêng. Accuracy top-1 tính trên mọi ảnh. Ở ngưỡng 0,80, app đưa 13 ảnh vào danh sách cần rà và tự đếm 59 ảnh. [Log test và ma trận nhầm lẫn](docs/test-metrics.txt) · [Dự đoán từng ảnh](docs/test-predictions.csv)

| Chỉ số test | Kết quả |
| --- | ---: |
| Accuracy top-1 | 68/72 = 94,44% |
| Độ chính xác của các lượt tự đếm | 58/59 = 98,31% |
| Tỷ lệ ảnh được tự đếm | 59/72 = 81,94% |

Cả hai mục tiêu đều đạt trên toàn tập test. Phiên `clay-mat` chỉ tự đếm được 12/18 ảnh (66,67%), thấp hơn mục tiêu 70%, nên khối lượng rà thủ công phụ thuộc điều kiện ảnh. Có **4 lỗi top-1**, trong đó **1 ảnh tự đếm sai** và **3 ảnh được chuyển sang rà**.

![Bốn ảnh nhận sai trên test với nhãn thật, dự đoán, điểm và quyết định của app](docs/test-errors-01.png)

| Ảnh | Nhãn thật → dự đoán | Điểm | Phân tích |
| --- | --- | ---: | --- |
| [sage-grid/008](data/images/sage-grid/008.jpg) | Vuông → tam giác | 75,6% | Thẻ xoay, nhỏ và nhạt trên nền kẻ. Biên yếu có thể khiến histogram cạnh kém ổn định. App chuyển ảnh sang rà. |
| [sage-grid/012](data/images/sage-grid/012.jpg) | Vuông → tam giác | 86,6% | Cạnh vuông mờ và màu gần nền. Mô hình vẫn cho điểm cao hơn ngưỡng, làm bộ đếm tăng nhầm một tam giác và thiếu một thẻ vuông. |
| [clay-mat/007](data/images/clay-mat/007.jpg) | Tròn → tam giác | 42,1% | Thẻ lệch về góc trên trái và nền có vân. Vị trí lệch có thể đổi phân bố các biên giữa các vùng HOG. App chuyển ảnh sang rà. |
| [clay-mat/012](data/images/clay-mat/012.jpg) | Tròn → vuông | 71,8% | Phần trên hình tròn bị che, tạo một cạnh phẳng. App chuyển dự đoán hình vuông sang rà. |

Phép đo phản ánh bốn phiên mô phỏng của cùng bộ sinh ảnh. Các điều kiện ảnh chụp thực tế, thẻ vật liệu khác và lô có nhiều hình trong một ảnh cần được đo riêng.

## 5. App

Ứng dụng desktop ShapeSort mở nhiều ảnh một lần và dùng `models/final.npz` để phân loại từng ảnh. Khi điểm top-1 đạt ngưỡng trong `models/conf.txt`, app cộng một vào bộ đếm tương ứng. Ảnh dưới ngưỡng nằm trong mục **Cần rà** và không góp vào tổng theo lớp. Lỗi đọc tệp được hiển thị riêng. Chọn một dòng để kiểm ảnh và dự đoán.

Demo: [bắt đầu](docs/demo/01-chon-anh.png) · [mẫu cần rà](docs/demo/02-can-ra.png) · [mẫu được đếm](docs/demo/03-da-dem.png)

Nút **Thử ảnh mẫu** chạy sáu ảnh từ tập validation. App đếm 2 thẻ tròn, 1 thẻ vuông và 2 thẻ tam giác. Ảnh `slate-table/002.jpg` có dự đoán tam giác với điểm 59,7%, được chọn để rà và nằm ngoài các bộ đếm theo hình. [Mã app](src/app.py) · [Giao diện desktop](src/ui.py)

## 6. Thử nghiệm thêm (tuỳ chọn)

So sánh đầu vào pixel xám chuẩn hóa và HOG trên đúng 540 ảnh train và 144 ảnh validation, cùng seed, kiến trúc MLP và quy tắc chọn checkpoint. Trên validation, đầu vào pixel gặp khó khi hình xoay hoặc lệch chỗ. HOG cải thiện cả accuracy top-1 và tỷ lệ tự đếm ở một điểm vận hành đạt yêu cầu độ chính xác.

| Đặc trưng | Epoch | Ngưỡng | Accuracy val | Độ chính xác tự đếm val | Tỷ lệ tự đếm val |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pixel xám 24 × 24 | 22 | 0,90 | 64,58% | 90,48% | 14,58% |
| HOG 48 × 48 | 60 | 0,80 | 97,22% | 99,23% | 90,28% |

Pixel không đạt đồng thời hai mục tiêu validation ở các ngưỡng đã thử. Mốc 0,90 là lựa chọn có tỷ lệ tự đếm cao nhất của pixel trong số các ngưỡng đạt độ chính xác tự đếm tối thiểu 90%. Test được dùng để đo cấu hình đã chọn là HOG, epoch 60, ngưỡng 0,80. [Bảng thử ngưỡng](docs/val-thresholds.csv)

## 7. Hạn chế và bước tiếp

App giả định mỗi tệp chứa đúng một thẻ gần giữa khung. Ảnh rỗng, trùng lặp, có nhiều thẻ, thẻ ngoài ba lớp hoặc nền thực tế quá phức tạp có thể làm sai bộ đếm. Điểm softmax là điểm tương đối giữa ba lớp, nên ảnh sai vẫn có thể được model chấm cao.

Nếu có thêm một tuần, thu ảnh thẻ thật trên nhiều bàn và nhiều thiết bị, giữ nguyên mỗi buổi chụp trong một tập. Đo lại hai chỉ số với các phiên mới, bổ sung ảnh không có thẻ để kiểm tra dự đoán ngoài phạm vi và xem lỗi theo nhóm tương phản trước khi điều chỉnh ngưỡng trên validation mới.

## 8. Cách chạy lại

Chạy từ thư mục gốc repo bằng Python 3.12. Trên Windows dùng môi trường ngắn ở thư mục tạm như bên dưới để tránh đường dẫn cài Qt quá dài.

```powershell
$LabVenv = Join-Path $env:TEMP "ai20k-day18-shapesort"
$env:PYTHONUTF8 = "1"
python -m venv $LabVenv
$LabPython = Join-Path $LabVenv "Scripts\python.exe"
& $LabPython -m pip install -r requirements.txt
& $LabPython -m src.app --sample
& $LabPython -m src.app --sample --cli
& $LabPython verify.py
```

Dùng `& $LabPython -m src.app` để mở app trống rồi bấm **Chọn ảnh…** hoặc **Thử ảnh mẫu**. Để xử lý ảnh bằng terminal, dùng `& $LabPython -m src.app --cli "duong-dan-anh.jpg"` và có thể thêm các đường dẫn ảnh khác sau đó.

Đo lại trực tiếp trên dữ liệu, trọng số và ngưỡng đã lưu bằng `& $LabPython -m src.evaluate`. Để tái tạo toàn bộ, chạy theo thứ tự dưới đây. Bước `generate` ghi lại các ảnh và manifest từ seed của bài. Bước `train` đọc train và validation. Bước `evaluate` đọc test và kiểm tra checksum của các tệp đã chốt.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
& $LabPython -m src.dataset generate
& $LabPython -m src.dataset audit --split test
& $LabPython -m src.train
& $LabPython -m src.evaluate
& $LabPython -m unittest discover -s tests -v
```

Dữ liệu nằm trong `data/images/`, chia tập theo `data/manifest.csv`. Trọng số, ngưỡng và cấu hình lần lượt nằm ở `models/final.npz`, `models/conf.txt` và `models/selection.json`. Log được ghi vào `docs/`. Trên macOS hoặc Linux, tạo venv và dùng Python của venv cho cùng các lệnh `-m` trên. Các file cần chạy và minh chứng đều có trong thư mục bài làm.
