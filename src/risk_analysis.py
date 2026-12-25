"""Independent checks on the submitted text. These never modify model inputs or predictions."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Tuple

import pandas as pd

_PAY_RANGE = (
    r"(?<!\w)(?:(?:USD|\$)\s*)?\d[\d,]*(?:\.\d+)?\s*(?:[-–—]|to)\s*"
    r"(?:(?:USD|\$)\s*)?\d[\d,]*(?:\.\d+)?\s*(?:USD\s*)?"
    r"(?:(?:per\s+|/\s*)(?:week|wk|hour|hr)|weekly|hourly)\b"
)

SUSPICIOUS_PATTERNS: List[Tuple[str, str]] = [
    (r"\bwork\s+from\s+home\b|\bhome\s+based\b|\bfrom\s+the\s+comfort\s+of\s+your\s+(?:own\s+)?home\b", "Nhấn mạnh làm việc tại nhà / thu nhập tại nhà"),
    (_PAY_RANGE, "Khoảng lương theo tuần hoặc giờ"),
    (r"\burgent(?:ly)?\b|\bget\s+started\s+right\s+now\b|\bapply\s+today\b", "Thúc giục ứng tuyển gấp (*URGENT* / Apply today)"),
    (r"\bno\s+experience\s+(?:is\s+)?(?:needed|required)\b|\bnot\s+required\b|\bno\s+special\s+skills\b", "Không yêu cầu kinh nghiệm / kỹ năng chuyên môn"),
    (r"\bdata\s+entry\b|\btypist\b|\bclerical\b|\bpayroll\b", "Công việc nhập liệu, đánh máy, hành chính hoặc tính lương"),
    (r"\bsigning\s+bonus\b|\btax\s+free\b|\bsix\s+figure\b", "Cam kết thưởng ký hợp đồng / miễn thuế / thu nhập 6 chữ số"),
    (r"\bnetwork\s+marketing\b|\baptitude\s+staffing\b|\bstaffing\s+solutions\b", "Cụm từ về tiếp thị mạng lưới hoặc dịch vụ nhân sự"),
    (r"#EMAIL_[a-f0-9]+#|\bcopy\s*&\s*paste\b", "Địa chỉ email đã ẩn hoặc yêu cầu sao chép và dán"),
]


@dataclass(frozen=True)
class SignalItem:
    """Single risk warning or trust signal shown in the demo UI."""

    severity: str  # "high", "medium", "low", "positive"
    title: str
    detail: str


def analyze_job_risks(record: Dict[str, object]) -> Tuple[List[SignalItem], List[SignalItem]]:
    """Analyze a raw job posting dict and return (risk_warnings, positive_signals)."""
    warnings_list: List[SignalItem] = []
    positives_list: List[SignalItem] = []

    def text(key: str) -> str:
        value = record.get(key)
        return "" if pd.isna(value) else str(value).strip()

    def flag(key: str) -> bool | None:
        value = pd.to_numeric(record.get(key), errors="coerce")
        if pd.isna(value) or value not in (0, 1):
            return None
        return bool(value)

    title = text("title")
    company_profile = text("company_profile")
    description = text("description")
    requirements = text("requirements")
    benefits = text("benefits")
    salary_range = text("salary_range")

    has_logo = flag("has_company_logo")
    telecommuting = flag("telecommuting")
    has_questions = flag("has_questions")

    # 1. Missing company profile (major EDA & model signal)
    if not company_profile:
        warnings_list.append(
            SignalItem(
                severity="medium",
                title="Thiếu phần giới thiệu công ty",
                detail="Kiểm tra tên doanh nghiệp, địa chỉ và tin tuyển dụng trên trang chính thức.",
            )
        )
    elif len(company_profile.split()) < 15:
        warnings_list.append(
            SignalItem(
                severity="medium",
                title="Phần giới thiệu công ty ngắn",
                detail=f"Phần giới thiệu có {len(company_profile.split())} từ. Hãy đối chiếu với trang của doanh nghiệp.",
            )
        )
    else:
        positives_list.append(
            SignalItem(
                severity="positive",
                title="Có phần giới thiệu công ty",
                detail=f"Cung cấp {len(company_profile.split())} từ mô tả doanh nghiệp.",
            )
        )

    # 2. Missing company logo
    if has_logo is False:
        warnings_list.append(
            SignalItem(
                severity="low",
                title="Không có logo công ty",
                detail="Đối chiếu tên công ty và địa chỉ liên hệ của người đăng.",
            )
        )
    elif has_logo is True:
        positives_list.append(
            SignalItem(
                severity="positive",
                title="Có logo công ty",
                detail="Logo có thể được sao chép. Hãy kiểm tra thêm tên miền của nhà tuyển dụng.",
            )
        )

    # 3. Screening questions
    if has_questions is False:
        warnings_list.append(
            SignalItem(
                severity="low",
                title="Không có câu hỏi sàng lọc",
                detail="Có thể hỏi nhà tuyển dụng về quy trình phỏng vấn và lựa chọn ứng viên.",
            )
        )
    elif has_questions is True:
        positives_list.append(
            SignalItem(
                severity="positive",
                title="Có câu hỏi sàng lọc ứng viên",
                detail="Nhà tuyển dụng thiết lập bước sàng lọc ứng viên.",
            )
        )

    # 4. Telecommuting flag
    if telecommuting:
        warnings_list.append(
            SignalItem(
                severity="low",
                title="Công việc làm từ xa",
                detail="Xác minh kênh liên hệ, cách bàn giao thiết bị và điều khoản thanh toán.",
            )
        )

    # 5. Missing / short requirements or description
    if not requirements:
        warnings_list.append(
            SignalItem(
                severity="medium",
                title="Thiếu yêu cầu ứng viên (requirements)",
                detail="Không nêu rõ kỹ năng, bằng cấp hoặc kinh nghiệm cần thiết.",
            )
        )
    elif len(requirements.split()) >= 15:
        positives_list.append(
            SignalItem(
                severity="positive",
                title="Có mô tả yêu cầu ứng viên",
                detail=f"Phần yêu cầu gồm {len(requirements.split())} từ.",
            )
        )

    if len(description.split()) < 25:
        warnings_list.append(
            SignalItem(
                severity="medium",
                title="Mô tả công việc ngắn hoặc thiếu chi tiết",
                detail=f"Phần description chỉ có {len(description.split())} từ.",
            )
        )

    if not benefits and not salary_range:
        warnings_list.append(
            SignalItem(
                severity="low",
                title="Thiếu thông tin lương và phúc lợi",
                detail="Hãy hỏi về mức lương, chu kỳ trả lương và phúc lợi trước khi nhận việc.",
            )
        )

    # Check each original field separately so matches cannot span field boundaries.
    fields = (title, company_profile, description, requirements, benefits, salary_range)
    matched_labels: List[str] = []
    for pattern, label in SUSPICIOUS_PATTERNS:
        if not any(re.search(pattern, field, flags=re.IGNORECASE) for field in fields):
            continue
        if pattern == _PAY_RANGE:
            warnings_list.append(SignalItem(
                severity="low",
                title=label,
                detail="Xác minh loại tiền, số giờ làm và điều kiện nhận mức lương này. "
                       "Quy tắc chỉ nhận diện cách ghi lương, chưa so sánh với thị trường.",
            ))
        else:
            matched_labels.append(label)

    if matched_labels:
        warnings_list.append(
            SignalItem(
                severity="medium",
                title="Nội dung nên đối chiếu với nhà tuyển dụng",
                detail="\n".join(f"- {label}" for label in matched_labels),
            )
        )

    return warnings_list, positives_list
