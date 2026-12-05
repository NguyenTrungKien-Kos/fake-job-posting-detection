# Fake Job Posting Detection

Hệ thống phát hiện tin tuyển dụng giả mạo (Real vs Fake) dựa trên bộ dữ liệu EMSCAD (`fake_job_postings.csv`), sử dụng pipeline tiền xử lý không rò rỉ dữ liệu (`JobPostingFeatureEngineer` + `ColumnTransformer` với TF-IDF, One-Hot Encoding, độ dài văn bản và missing indicators) kết hợp mô hình tốt nhất trên tập Test (**MLP Neural Network (Tuned)** — `F1(Fake) = 0.8511`, `PR-AUC = 0.9246`, `ROC-AUC = 0.9899`).

## Cấu trúc chính

- `src/eda.py`: Phân tích dữ liệu khám phá (EDA) và sinh biểu đồ.
- `src/preprocessing.py`, `src/prepare_data.py`: Chia tách dữ liệu phân tầng (70/15/15) và xây dựng pipeline tiền xử lý.
- `src/modeling.py`, `src/train.py`: Huấn luyện baseline, xử lý mất cân bằng dữ liệu và tinh chỉnh siêu tham số bằng `StratifiedKFold`.
- `src/evaluation.py`, `src/evaluate.py`: Đánh giá cuối cùng trên tập Test và trích xuất đặc trưng quan trọng.
- `src/package_model.py`: Đóng gói toàn bộ pipeline tiền xử lý + mô hình tốt nhất vào `models/fake_job_pipeline.joblib`.
- `src/risk_analysis.py`: Phân tích các yếu tố rủi ro và tín hiệu đáng tin cậy của tin tuyển dụng.
- `app/app.py`, `app/samples.py`: Ứng dụng demo tương tác bằng Streamlit.

## Chạy demo trên máy cá nhân

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

*(Nếu muốn chạy lại đầy đủ các notebook phân tích/trực quan hóa, cài thêm từ `requirements-dev.txt`.)*

## Deploy lên Streamlit Community Cloud

1. Commit và push toàn bộ mã nguồn cùng `models/fake_job_pipeline.joblib` lên GitHub.
2. Truy cập [share.streamlit.io](https://share.streamlit.io) và chọn **Create app**.
3. Chọn repository `NguyenTrungKien-Kos/fake-job-posting-detection`, branch `main`, và **Main file path** là `app/app.py`.
4. Trong **Advanced settings**, chọn **Python 3.12** (hoặc **3.13**) rồi nhấn **Deploy** để nhận đường link công khai.
