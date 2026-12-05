"""Risk-factor heuristics and trust-signal analysis for job postings (aligned with EDA & Step 5 features)."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Tuple

SUSPICIOUS_PATTERNS: List[Tuple[str, str]] = [
    (r"\bwork\s+from\s+home\b|\bhome\s+based\b|\bfrom\s+the\s+comfort\s+of\s+your\s+(?:own\s+)?home\b", "Nhấn mạnh làm việc tại nhà / thu nhập tại nhà"),
    (r"\$\s*\d[\d,]*(?:\.\d+)?\s*(?:-|to)\s*\$?\s*\d[\d,]*(?:\.\d+)?\s*(?:per\s+week|/\s*week|weekly|per\s+hour|/\s*hr)", "Hứa hẹn mức lương cao bất thường theo tuần/giờ"),
    (r"\burgent(?:ly)?\b|\bget\s+started\s+right\s+now\b|\bapply\s+today\b", "Thúc giục ứng tuyển gấp (*URGENT* / Apply today)"),
    (r"\bno\s+experience\s+(?:is\s+)?(?:needed|required)\b|\bnot\s+required\b|\bno\s+special\s+skills\b", "Không yêu cầu kinh nghiệm / kỹ năng chuyên môn"),
    (r"\bdata\s+entry\b|\btypist\b|\bclerical\b|\bpayroll\b", "Nhóm công việc nhập liệu / đánh máy / hành chính dễ bị giả mạo"),
    (r"\bsigning\s+bonus\b|\btax\s+free\b|\bsix\s+figure\b", "Cam kết thưởng ký hợp đồng / miễn thuế / thu nhập 6 chữ số"),
    (r"\bnetwork\s+marketing\b|\baptitude\s+staffing\b|\bstaffing\s+solutions\b", "Cụm từ xuất hiện nhiều trong mẫu tin giả của mô hình"),
    (r"#EMAIL_[a-f0-9]+#|\bcopy\s*&\s*paste\b", "Yêu cầu gửi hồ sơ qua email cá nhân/ẩn danh"),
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

    title = str(record.get("title") or "").strip()
    company_profile = str(record.get("company_profile") or "").strip()
    description = str(record.get("description") or "").strip()
    requirements = str(record.get("requirements") or "").strip()
    benefits = str(record.get("benefits") or "").strip()
    salary_range = str(record.get("salary_range") or "").strip()

    has_logo = int(record.get("has_company_logo") or 0)
    telecommuting = int(record.get("telecommuting") or 0)
    has_questions = int(record.get("has_questions") or 0)

    # 1. Missing company profile (major EDA & model signal)
    if not company_profile:
        warnings_list.append(
            SignalItem(
                severity="high",
                title="Thiếu thông tin giới thiệu công ty (company_profile)",
                detail="Tin không mô tả doanh nghiệp, lịch sử hoặc quy mô hoạt động — yếu tố rủi ro cao nhất trong EDA.",
            )
        )
    elif len(company_profile.split()) < 15:
        warnings_list.append(
            SignalItem(
                severity="medium",
                title="Thông tin công ty quá sơ sài",
                detail=f"Phần company_profile chỉ có {len(company_profile.split())} từ, thiếu thông tin xác thực.",
            )
        )
    else:
        positives_list.append(
            SignalItem(
                severity="positive",
                title="Có phần giới thiệu công ty chi tiết",
                detail=f"Cung cấp {len(company_profile.split())} từ mô tả doanh nghiệp.",
            )
        )

    # 2. Missing company logo
    if has_logo == 0:
        warnings_list.append(
            SignalItem(
                severity="high",
                title="Không có logo công ty (has_company_logo = 0)",
                detail="Các tin tuyển dụng giả mạo thường không đính kèm logo chính thức của doanh nghiệp.",
            )
        )
    else:
        positives_list.append(
            SignalItem(
                severity="positive",
                title="Có logo công ty (has_company_logo = 1)",
                detail="Tin đăng có gắn logo doanh nghiệp.",
            )
        )

    # 3. Screening questions
    if has_questions == 0:
        warnings_list.append(
            SignalItem(
                severity="low",
                title="Không có câu hỏi sàng lọc (has_questions = 0)",
                detail="Tin thật thường kèm câu hỏi đánh giá sơ bộ ứng viên.",
            )
        )
    else:
        positives_list.append(
            SignalItem(
                severity="positive",
                title="Có câu hỏi sàng lọc ứng viên (has_questions = 1)",
                detail="Nhà tuyển dụng thiết lập bước sàng lọc ứng viên.",
            )
        )

    # 4. Telecommuting flag
    if telecommuting == 1:
        warnings_list.append(
            SignalItem(
                severity="medium",
                title="Công việc làm từ xa (telecommuting = 1)",
                detail="Tỷ lệ tin giả ở nhóm việc làm từ xa cao hơn mặt bằng chung, cần kiểm tra kỹ pháp nhân công ty.",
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
                title="Yêu cầu chuyên môn rõ ràng",
                detail=f"Phần requirements gồm {len(requirements.split())} từ.",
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
                detail="Cả salary_range và benefits đều để trống.",
            )
        )

    # 6. Suspicious text patterns
    combined_raw = " ".join([title, company_profile, description, requirements, benefits])
    matched_labels: List[str] = []
    for pattern, label in SUSPICIOUS_PATTERNS:
        if re.search(pattern, combined_raw, flags=re.IGNORECASE):
            matched_labels.append(label)

    if matched_labels:
        warnings_list.append(
            SignalItem(
                severity="high",
                title=f"Phát hiện {len(matched_labels)} dấu hiệu ngôn ngữ đáng ngờ",
                detail="; ".join(matched_labels) + ".",
            )
        )

    return warnings_list, positives_list
