"""Step 6.2: Streamlit demo app for Fake Job Posting Detection."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict

import joblib
import nltk
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.samples import EMPTY_SAMPLE, SAMPLE_POSTINGS  # noqa: E402
from src.modeling import get_positive_scores  # noqa: E402
from src.risk_analysis import SignalItem, analyze_job_risks  # noqa: E402

PIPELINE_PATH = PROJECT_ROOT / "models" / "fake_job_pipeline.joblib"
METADATA_PATH = PROJECT_ROOT / "reports" / "packaged_model_info.json"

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


def _ensure_nltk_stopwords() -> None:
    """Download English stopwords on fresh cloud environments if not cached locally."""
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        try:
            nltk.download("stopwords", quiet=True)
        except Exception:
            pass


@st.cache_resource(show_spinner="Đang tải pipeline mô hình...")
def load_pipeline_and_info() -> tuple[Any, Dict[str, Any]]:
    """Load the packaged joblib Pipeline (or build it on demand from Step 3-5 artifacts)."""
    _ensure_nltk_stopwords()
    if not PIPELINE_PATH.exists():
        from src.package_model import build_full_pipeline

        pipeline, metadata = build_full_pipeline(
            models_dir=PROJECT_ROOT / "models",
            reports_dir=PROJECT_ROOT / "reports",
            output_path=PIPELINE_PATH,
        )
    else:
        pipeline = joblib.load(PIPELINE_PATH)
        if METADATA_PATH.exists():
            with open(METADATA_PATH, "r", encoding="utf-8") as f:
                metadata = json.load(f)
        else:
            metadata = {
                "model_name": type(pipeline.named_steps.get("classifier")).__name__,
                "pipeline_steps": [name for name, _ in pipeline.steps],
            }
    return pipeline, metadata


def _ensure_option(value: Any, options: list[str]) -> list[str]:
    text = str(value or "").strip() or "Unknown"
    return options if text in options else [options[0], text, *options[1:]]


def _apply_sample(sample_name: str) -> None:
    sample = SAMPLE_POSTINGS.get(sample_name, EMPTY_SAMPLE)
    for key, val in sample.items():
        st.session_state[f"input_{key}"] = val
    st.session_state["selected_sample"] = sample_name
    st.session_state["run_prediction"] = sample_name != "-- Nhập thủ công (Trống) --"


def _init_session_state() -> None:
    if "selected_sample" not in st.session_state:
        _apply_sample("-- Nhập thủ công (Trống) --")
    if "run_prediction" not in st.session_state:
        st.session_state["run_prediction"] = False


def _collect_input_record() -> Dict[str, Any]:
    return {
        "title": st.session_state["input_title"],
        "company_profile": st.session_state["input_company_profile"],
        "description": st.session_state["input_description"],
        "requirements": st.session_state["input_requirements"],
        "benefits": st.session_state["input_benefits"],
        "salary_range": st.session_state["input_salary_range"],
        "location": st.session_state["input_location"],
        "department": st.session_state["input_department"],
        "employment_type": st.session_state["input_employment_type"],
        "required_experience": st.session_state["input_required_experience"],
        "required_education": st.session_state["input_required_education"],
        "industry": st.session_state["input_industry"],
        "function": st.session_state["input_function"],
        "has_company_logo": int(bool(st.session_state["input_has_company_logo"])),
        "telecommuting": int(bool(st.session_state["input_telecommuting"])),
        "has_questions": int(bool(st.session_state["input_has_questions"])),
    }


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
        st.caption("Tải nhanh một tin tuyển dụng từ tập Test để kiểm thử mô hình.")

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
        if isinstance(metrics, dict):
            st.markdown("**Hiệu năng tập Test:**")
            c1, c2 = st.columns(2)
            c1.metric("F1 (Fake)", f"{metrics['f1_fake']:.4f}")
            c2.metric("PR-AUC", f"{metrics['pr_auc']:.4f}")
            c3, c4 = st.columns(2)
            c3.metric("Precision", f"{metrics['precision_fake']:.4f}")
            c4.metric("Recall", f"{metrics['recall_fake']:.4f}")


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
        "để dự đoán **Real / Fake**, độ tin cậy (%) và phân tích các yếu tố rủi ro."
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

        flag_col1, flag_col2, flag_col3 = st.columns(3)
        with flag_col1:
            st.checkbox("Có logo công ty (has_company_logo)", key="input_has_company_logo")
        with flag_col2:
            st.checkbox("Làm việc từ xa (telecommuting)", key="input_telecommuting")
        with flag_col3:
            st.checkbox("Có câu hỏi sàng lọc (has_questions)", key="input_has_questions")

        with st.expander("Thông tin bổ sung (tùy chọn)", expanded=False):
            opt_c1, opt_c2 = st.columns(2)
            with opt_c1:
                st.text_input("Địa điểm (location)", key="input_location", placeholder="Ví dụ: US, NY, New York")
                st.text_input("Phòng ban (department)", key="input_department", placeholder="Ví dụ: Engineering")
                st.text_input("Khoảng lương (salary_range)", key="input_salary_range", placeholder="Ví dụ: 85-140")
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
        has_content = any(
            str(record[col]).strip()
            for col in ("title", "company_profile", "description", "requirements", "benefits")
        )

        if not st.session_state["run_prediction"]:
            st.info(
                "Hãy nhập thông tin tin tuyển dụng hoặc chọn một **mẫu test có sẵn** ở thanh bên trái, "
                "sau đó nhấn **Phân tích & Dự đoán**."
            )
            return

        if not has_content:
            st.warning("Vui lòng nhập ít nhất tiêu đề hoặc mô tả công việc để hệ thống phân tích.")
            return

        input_df = pd.DataFrame([record])
        pred_label = int(pipeline.predict(input_df)[0])
        prob_fake = float(get_positive_scores(pipeline, input_df)[0])
        prob_fake = max(0.0, min(1.0, prob_fake))
        prob_real = 1.0 - prob_fake
        confidence = prob_fake if pred_label == 1 else prob_real

        if pred_label == 1:
            st.error(
                f"### 🚨 DỰ ĐOÁN: FAKE (TIN GIẢ MẠO)\n"
                f"Độ tin cậy của mô hình: **{confidence * 100:.2f}%**"
            )
        else:
            st.success(
                f"### ✅ DỰ ĐOÁN: REAL (TIN HỢP LỆ)\n"
                f"Độ tin cậy của mô hình: **{confidence * 100:.2f}%**"
            )

        m1, m2, m3 = st.columns(3)
        m1.metric("Kết luận", "Fake (1)" if pred_label == 1 else "Real (0)")
        m2.metric("Độ tin cậy", f"{confidence * 100:.2f}%")
        m3.metric("Xác suất Fake", f"{prob_fake * 100:.2f}%")

        st.caption("Mức độ rủi ro giả mạo theo xác suất mô hình:")
        st.progress(prob_fake, text=f"P(Fake) = {prob_fake * 100:.1f}%  |  P(Real) = {prob_real * 100:.1f}%")

        st.divider()
        st.markdown("#### ⚠️ Cảnh báo yếu tố rủi ro & Tín hiệu kiểm tra")
        risk_warnings, positive_signals = analyze_job_risks(record)

        if risk_warnings:
            for item in risk_warnings:
                _render_signal_item(item)
        else:
            st.success("Không phát hiện yếu tố rủi ro rõ rệt về cấu trúc và nội dung.", icon="🛡️")

        if positive_signals:
            with st.expander(f"Tín hiệu đáng tin cậy ({len(positive_signals)})", expanded=(pred_label == 0)):
                for item in positive_signals:
                    _render_signal_item(item)


if __name__ == "__main__":
    main()
