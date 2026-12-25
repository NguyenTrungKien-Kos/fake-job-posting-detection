# Fake Job Posting Detection

Ứng dụng phân loại tin tuyển dụng tiếng Anh thành tin thật hoặc tin giả dựa trên bộ dữ liệu EMSCAD. Ứng dụng dùng văn bản, độ dài các trường và thông tin về doanh nghiệp để dự đoán. Các cảnh báo bên dưới kết quả dựa trên quy tắc riêng.

**Mô hình demo có sẵn** là `LinearSVC (Tuned)` (được chọn theo F1 trên tập validation sau khi loại 281 tin trùng lặp). Trên 2.640 tin của tập test độc lập (`128` tin giả), mô hình đạt F1 lớp tin giả `0,8851`, Precision `0,9720`, Recall `0,8125`, PR-AUC `0,9100` và ROC-AUC `0,9888`. Vì `LinearSVC` không trả về xác suất hậu nghiệm, ứng dụng hiển thị nhãn dự đoán kèm các cảnh báo kiểm tra theo quy tắc.

## Cấu trúc chính

- `src/eda.py`: Phân tích dữ liệu khám phá (EDA) và sinh biểu đồ.
- `src/preprocessing.py`, `src/prepare_data.py`: Chia tách dữ liệu phân tầng (70/15/15) và xây dựng pipeline tiền xử lý.
- `src/modeling.py`, `src/train.py`: Huấn luyện baseline, xử lý mất cân bằng dữ liệu và tinh chỉnh siêu tham số bằng `StratifiedKFold`.
- `src/evaluation.py`, `src/evaluate.py`: Đánh giá cuối cùng trên tập Test và trích xuất đặc trưng quan trọng.
- `src/package_model.py` đóng gói bộ tiền xử lý và mô hình đã chọn trên tập validation vào `models/fake_job_pipeline.joblib`.
- `src/unsupervised.py` phân tích dữ liệu bằng TruncatedSVD, t-SNE và KMeans.
- `src/risk_analysis.py`: Phân tích các yếu tố rủi ro và tín hiệu đáng tin cậy của tin tuyển dụng.
- `app/app.py`, `app/samples.py`: Ứng dụng demo tương tác bằng Streamlit.

## Chạy demo trên máy cá nhân

Chạy từ thư mục gốc của dự án với Python 3.12. Mô hình đi kèm chạy được khi chưa có thư mục `data/` và không cần tải dữ liệu NLTK khi khởi động.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/app.py
```

### Cách đọc kết quả

Nhập cả tiêu đề và mô tả công việc bằng tiếng Anh. Với logo, hình thức làm việc từ xa và câu hỏi sàng lọc, chọn **Có**, **Không** hoặc **Không rõ**. Mỗi mục chưa rõ được thử với cả hai giá trị có thể có. Nếu dự đoán thay đổi giữa các tổ hợp, ứng dụng hiển thị từng kết quả và không chốt một nhãn chung.

Xác suất tin giả do mô hình ước lượng chưa được hiệu chuẩn. Khi có nhiều tổ hợp, hai đầu của khoảng hiển thị là giá trị nhỏ nhất và lớn nhất mà mô hình trả về. Kết quả chỉ hỗ trợ sàng lọc.

Nhánh TF-IDF loại chữ số, ký hiệu tiền tệ và các ký tự ngoài a–z khi tạo từ khóa. Mô hình học máy chỉ dùng cờ `missing_salary_range` để ghi nhận trường lương có bị bỏ trống hay không. Tám quy tắc nhận diện mẫu văn bản đọc nội dung gốc, bao gồm cả `salary_range`, để gợi ý những điểm cần xác minh. Các quy tắc này hoạt động độc lập với mô hình phân loại và không điều chỉnh dự đoán. Ví dụ, quy tắc lương nhận diện khoảng lương theo giờ hoặc tuần nhưng không đánh giá mức lương theo thị trường. Thiếu logo hoặc làm việc từ xa không đủ để kết luận tin giả.

## Kiểm thử và huấn luyện lại

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

Để huấn luyện, tải [bộ dữ liệu EMSCAD trên Kaggle](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) và giải nén thành `data/fake_job_postings.csv`. Chạy lại bước chuẩn bị dữ liệu nếu còn các tệp từ phiên bản cũ. Các lệnh sau cập nhật báo cáo và thay thế mô hình demo ở bước đóng gói.

```bash
python src/eda.py
python src/prepare_data.py
python src/train.py
python src/evaluate.py
python src/unsupervised.py
python src/package_model.py
```

Quy trình mới loại 281 dòng trùng sau khi bỏ qua `job_id`, rồi chia 17.599 tin thành 12.319 tin huấn luyện, 2.640 tin validation và 2.640 tin test. Mỗi lượt kiểm định chéo học lại TF-IDF, mã hóa danh mục và chuẩn hóa số trên phần huấn luyện của lượt đó. Bước đóng gói chọn mô hình theo F1 lớp tin giả trên validation, dùng Average Precision nếu bằng điểm.

Để đối chiếu lần chia cũ chưa loại tin trùng, dùng `split_dataset(df, legacy=True)` với CSV gốc. Nếu triển khai mô hình XGBoost sau khi huấn luyện lại, thêm `xgboost==3.5.0` vào môi trường chạy ứng dụng. Với LinearSVC, ứng dụng chỉ hiển thị nhãn dự đoán vì mô hình không trả về xác suất.

## Deploy lên Streamlit Community Cloud

1. Commit và push toàn bộ mã nguồn cùng `models/fake_job_pipeline.joblib` lên GitHub.
2. Truy cập [share.streamlit.io](https://share.streamlit.io) và chọn **Create app**.
3. Chọn repository `NguyenTrungKien-Kos/fake-job-posting-detection`, branch `main`, và **Main file path** là `app/app.py`.
4. Trong **Advanced settings**, chọn **Python 3.12** (hoặc **3.13**) rồi nhấn **Deploy** để nhận đường link công khai.
