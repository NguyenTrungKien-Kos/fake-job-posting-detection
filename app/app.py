"""Step 6.2: Streamlit demo app for Fake Job Posting Detection."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict

import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if sys.path[0] != str(PROJECT_ROOT):
    # Streamlit puts app/ first, where app.py would shadow the app package.
    if str(PROJECT_ROOT) in sys.path:
        sys.path.remove(str(PROJECT_ROOT))
    sys.path.insert(0, str(PROJECT_ROOT))

from app.prediction import FLAG_LABELS, predict_scenarios  # noqa: E402
from app.samples import EMPTY_SAMPLE, SAMPLE_POSTINGS  # noqa: E402
from src.risk_analysis import SignalItem, analyze_job_risks  # noqa: E402

PIPELINE_PATH = PROJECT_ROOT / "models" / "fake_job_pipeline.joblib"
METADATA_PATH = PROJECT_ROOT / "reports" / "packaged_model_info.json"
FLAG_OPTIONS = {None: "Không rõ", 1: "Có", 0: "Không"}
FLAG_VALUES = {label: value for value, label in FLAG_OPTIONS.items()}

EMPLOYMENT_OPTIONS = ["Unknown", "Full-time", "Part-time", "Contract", "Temporary", "Other"]
EXPERIENCE_OPTIONS = [
    "Unknown",
    "Internship",
    "Entry level",
    "Associate",
    "Mid-Senior level",
    "Director",
    "Executive",
    "Not Applicable",
]
EDUCATION_OPTIONS = [
    "Unknown",
    "Unspecified",
    "High School or equivalent",
    "Some High School Coursework",
    "Vocational",
    "Vocational - HS Diploma",
    "Certification",
    "Some College Coursework Completed",
    "Associate Degree",
    "Bachelor's Degree",
    "Master's Degree",
    "Professional",
    "Doctorate",
]
INDUSTRY_OPTIONS = [
    "Unknown",
    "Information Technology and Services",
    "Computer Software",
    "Internet",
    "Marketing and Advertising",
    "Financial Services",
    "Education Management",
    "Hospital & Health Care",
    "Telecommunications",
    "Consumer Services",
    "Oil & Energy",
    "Retail",
    "Health, Wellness and Fitness",
    "Leisure, Travel & Tourism",
    "Accounting",
    "Staffing and Recruiting",
]
FUNCTION_OPTIONS = [
    "Unknown",
    "Information Technology",
    "Engineering",
    "Sales",
    "Customer Service",
    "Marketing",
    "Administrative",
    "Design",
    "Health Care Provider",
    "Management",
    "Education",
    "Accounting/Auditing",
    "Data Analyst",
    "Other",
]


@st.cache_resource(show_spinner="Đang tải pipeline mô hình...")
def load_pipeline_and_info() -> tuple[Any, Dict[str, Any]]:
    """Load the packaged joblib Pipeline (or build it on demand from Step 3-5 artifacts)."""
    if not PIPELINE_PATH.exists():
        from src.package_model import build_full_pipeline

        pipeline, metadata = build_full_pipeline(
            models_dir=PROJECT_ROOT / "models",
            reports_dir=PROJECT_ROOT / "reports",
            output_path=PIPELINE_PATH,
        )
    else:
        pipeline = joblib.load(PIPELINE_PATH)
        metadata = {
            "model_name": type(pipeline.named_steps["classifier"]).__name__,
            "pipeline_steps": [name for name, _ in pipeline.steps],
        }
        if METADATA_PATH.exists():
            try:
                saved = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                saved = {}
            if isinstance(saved, dict) and saved.get("file_size_bytes") == PIPELINE_PATH.stat().st_size:
                metadata.update(saved)
    return pipeline, metadata


def _ensure_option(value: Any, options: list[str]) -> list[str]:
    text = str(value or "").strip() or "Unknown"
    return options if text in options else [options[0], text, *options[1:]]


def _apply_sample(sample_name: str) -> None:
    sample = SAMPLE_POSTINGS.get(sample_name, EMPTY_SAMPLE)
    for key, val in sample.items():
        st.session_state[f"input_{key}"] = FLAG_OPTIONS[val] if key in FLAG_LABELS else val
    st.session_state["selected_sample"] = sample_name
    st.session_state["run_prediction"] = sample_name != "-- Nhập thủ công (Trống) --"


def _init_session_state() -> None:
    if "selected_sample" not in st.session_state:
        _apply_sample("-- Nhập thủ công (Trống) --")
    # Streamlit sessions opened before the three-way controls may still hold checkbox values.
    for key in FLAG_LABELS:
        field = f"input_{key}"
        if st.session_state.get(field) not in FLAG_VALUES:
            sample = SAMPLE_POSTINGS.get(st.session_state["selected_sample"], EMPTY_SAMPLE)
            st.session_state[field] = FLAG_OPTIONS[sample[key]]
    if "run_prediction" not in st.session_state:
        st.session_state["run_prediction"] = False


def _collect_input_record() -> Dict[str, Any]:
    record = {key: st.session_state[f"input_{key}"] for key in EMPTY_SAMPLE}
    for key in FLAG_LABELS:
        record[key] = FLAG_VALUES[record[key]]
    return record


def _format_probability(score: float) -> str:
    if 0 < score < 0.0001:
        return "<0.01%"
    if 0.9999 < score < 1:
        return ">99.99%"
    return f"{score:.2%}"


def _render_prediction(results: pd.DataFrame) -> None:
    labels = set(results["label"])
    if labels == {1}:
        st.warning("### Dự đoán của mô hình · Tin giả (Fake)")
    elif labels == {0}:
        st.info("### Dự đoán của mô hình · Tin thật (Real)")
    else:
        st.warning("**Chưa thể đưa ra một dự đoán duy nhất.** Kết quả thay đổi theo thông tin chưa rõ.")

    if len(results) > 1:
        st.caption(
            f"Đã thử cả {len(results)} tổ hợp Có/Không cho các mục chưa rõ. "
            "Bạn có thể bổ sung thông tin để thu hẹp kết quả."
        )

    if "prob_fake" in results:
        scores = results["prob_fake"]
        low, high = _format_probability(scores.min()), _format_probability(scores.max())
        st.metric("Xác suất mô hình ước lượng cho tin giả", low if low == high else f"{low} – {high}")
        st.caption("Xác suất chưa được hiệu chuẩn. Kết quả chỉ hỗ trợ sàng lọc tin tuyển dụng.")
    else:
        st.caption("Mô hình này chỉ phân loại tin và không cung cấp xác suất.")

    if len(results) > 1:
        with st.expander("Xem kết quả từng tổ hợp"):
            table = results.copy()
            for key in FLAG_LABELS:
                if key in table:
                    table[key] = table[key].map(FLAG_OPTIONS)
            table["label"] = table["label"].map({0: "Real", 1: "Fake"})
            if "prob_fake" in table:
                table["prob_fake"] = table["prob_fake"].map(_format_probability)
            st.dataframe(
                table.rename(columns={**FLAG_LABELS, "label": "Dự đoán", "prob_fake": "P(Fake) ước lượng"}),
                hide_index=True,
            )


def _render_signal_item(item: SignalItem) -> None:
    if item.severity == "high":
        st.error(f"**{item.title}**\n\n{item.detail}", icon="🚨")
    elif item.severity == "medium":
        st.warning(f"**{item.title}**\n\n{item.detail}", icon="⚠️")
    elif item.severity == "low":
        st.info(f"**{item.title}**\n\n{item.detail}", icon="ℹ️")
    else:
        st.success(f"**{item.title}**\n\n{item.detail}", icon="✅")


def _render_sidebar(metadata: Dict[str, Any]) -> None:
    with st.sidebar:
        st.header("🧪 Chọn nhanh mẫu test")
        st.caption("Tải nhanh một tin tuyển dụng mẫu để kiểm thử mô hình.")

        sample_names = list(SAMPLE_POSTINGS.keys())
        st.selectbox(
            "Mẫu tin có sẵn",
            options=sample_names,
            key="selected_sample",
            on_change=lambda: _apply_sample(st.session_state["selected_sample"]),
        )

        st.button(
            "🔄 Xóa trắng form",
            use_container_width=True,
            on_click=_apply_sample,
            args=("-- Nhập thủ công (Trống) --",),
        )

        st.divider()
        st.subheader("📦 Thông tin Pipeline")
        st.markdown(f"**Mô hình:** `{metadata.get('model_name', 'MLP Neural Network (Tuned)')}`")
        steps = metadata.get("pipeline_steps", [])
        if steps:
            st.markdown("**Luồng xử lý:** `" + " → ".join(steps) + "`")

        metrics = metadata.get("verified_test_metrics")
        required_metrics = ("f1_fake", "pr_auc", "precision_fake", "recall_fake")
        if isinstance(metrics, dict) and all(isinstance(metrics.get(k), (int, float)) for k in required_metrics):
            st.markdown("**Hiệu năng tập Test:**")
            c1, c2 = st.columns(2)
            c1.metric("F1 (Fake)", f"{metrics['f1_fake']:.4f}")
            c2.metric("PR-AUC", f"{metrics['pr_auc']:.4f}")
            c3, c4 = st.columns(2)
            c3.metric("Precision", f"{metrics['precision_fake']:.4f}")
            c4.metric("Recall", f"{metrics['recall_fake']:.4f}")
            if "held-out test set" in metadata.get("selection_basis", ""):
                st.caption("Bản demo cũ dùng tập test để chọn mô hình. Điểm trên có thể cao hơn khi gặp tin mới.")


def main() -> None:
    st.set_page_config(
        page_title="Fake Job Posting Detection",
        page_icon="🕵️",
        layout="wide",
    )
    _init_session_state()

    st.title("🕵️ Hệ thống Phát hiện Tin Tuyển dụng Giả mạo")
    st.caption(
        "Nhập hoặc dán nội dung tin tuyển dụng bên dưới (hoặc chọn nhanh mẫu ở thanh bên trái) "
        "để phân tích tin. Hãy nhập cả tiêu đề và mô tả bằng tiếng Anh. Các trường có dấu * là bắt buộc."
    )

    try:
        pipeline, metadata = load_pipeline_and_info()
    except Exception as exc:
        st.error(
            f"Không thể tải pipeline mô hình ({type(exc).__name__}: {exc}). "
            "Hãy chạy `python src/package_model.py` trước khi khởi động app."
        )
        st.stop()

    _render_sidebar(metadata)

    col_form, col_result = st.columns([1.25, 1.0], gap="large")

    with col_form:
        st.subheader("📝 Thông tin tin tuyển dụng")

        st.text_input(
            "Tiêu đề công việc (title) *",
            key="input_title",
            placeholder="Ví dụ: Front End Developer / Data Entry Clerk...",
        )
        st.text_area(
            "Giới thiệu công ty (company_profile)",
            key="input_company_profile",
            height=115,
            placeholder="Dán đoạn giới thiệu về công ty, lịch sử, sản phẩm, địa chỉ văn phòng...",
        )
        st.text_area(
            "Mô tả công việc (description) *",
            key="input_description",
            height=155,
            placeholder="Dán mô tả chi tiết công việc, trách nhiệm, mức lương, cách ứng tuyển...",
        )
        st.text_area(
            "Yêu cầu ứng viên (requirements)",
            key="input_requirements",
            height=115,
            placeholder="Dán yêu cầu kỹ năng, kinh nghiệm, bằng cấp...",
        )

        for column, (key, label) in zip(st.columns(3), FLAG_LABELS.items(), strict=True):
            column.selectbox(label, options=list(FLAG_VALUES), key=f"input_{key}")

        with st.expander("Thông tin bổ sung (tùy chọn)", expanded=False):
            opt_c1, opt_c2 = st.columns(2)
            with opt_c1:
                st.text_input("Địa điểm (location)", key="input_location", placeholder="Ví dụ: US, NY, New York")
                st.text_input("Phòng ban (department)", key="input_department", placeholder="Ví dụ: Engineering")
                st.text_input(
                    "Khoảng lương (salary_range)", key="input_salary_range", placeholder="Ví dụ: $20–$30 per hour",
                    help="Mô hình chỉ ghi nhận có điền lương hay không. Phần kiểm tra theo quy tắc đọc cả nội dung bạn nhập.",
                )
                st.selectbox(
                    "Loại hình (employment_type)",
                    options=_ensure_option(st.session_state["input_employment_type"], EMPLOYMENT_OPTIONS),
                    key="input_employment_type",
                )
            with opt_c2:
                st.selectbox(
                    "Kinh nghiệm (required_experience)",
                    options=_ensure_option(st.session_state["input_required_experience"], EXPERIENCE_OPTIONS),
                    key="input_required_experience",
                )
                st.selectbox(
                    "Học vấn (required_education)",
                    options=_ensure_option(st.session_state["input_required_education"], EDUCATION_OPTIONS),
                    key="input_required_education",
                )
                st.selectbox(
                    "Ngành nghề (industry)",
                    options=_ensure_option(st.session_state["input_industry"], INDUSTRY_OPTIONS),
                    key="input_industry",
                )
                st.selectbox(
                    "Chức năng (function)",
                    options=_ensure_option(st.session_state["input_function"], FUNCTION_OPTIONS),
                    key="input_function",
                )
            st.text_area("Phúc lợi (benefits)", key="input_benefits", height=85)

        if st.button("🔍 Phân tích & Dự đoán", type="primary", use_container_width=True):
            st.session_state["run_prediction"] = True

    with col_result:
        st.subheader("📊 Kết quả phân tích")
        record = _collect_input_record()

        if not st.session_state["run_prediction"]:
            st.info(
                "Hãy nhập thông tin tin tuyển dụng hoặc chọn một **mẫu test có sẵn** ở thanh bên trái, "
                "sau đó nhấn **Phân tích & Dự đoán**."
            )
            return

        required = {"title": "tiêu đề công việc", "description": "mô tả công việc"}
        missing = [label for key, label in required.items() if not record[key].strip()]
        if missing:
            for label in missing:
                st.warning(f"Vui lòng nhập {label}.")
            return

        _render_prediction(predict_scenarios(pipeline, record))

        st.divider()
        st.markdown("#### Những điểm cần kiểm tra")
        st.caption(
            "Các quy tắc đọc riêng nội dung gốc và không thay đổi dự đoán của mô hình. "
            "Một dấu hiệu riêng lẻ không đủ để kết luận tin giả. Hãy xác minh qua kênh chính thức của doanh nghiệp."
        )
        risk_warnings, positive_signals = analyze_job_risks(record)

        if risk_warnings:
            for item in risk_warnings:
                _render_signal_item(item)
        else:
            st.success("Không phát hiện yếu tố rủi ro rõ rệt về cấu trúc và nội dung.", icon="🛡️")

        if positive_signals:
            with st.expander(f"Thông tin tích cực trong tin ({len(positive_signals)})"):
                for item in positive_signals:
                    _render_signal_item(item)


if __name__ == "__main__":
    main()
