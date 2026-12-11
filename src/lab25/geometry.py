"""Hình học box & thống kê. Hệ chuẩn duy nhất: [xmin, ymin, xmax, ymax] trong 0–1000."""
from __future__ import annotations

import math

from .constants import ABSTAIN_REASONS, BOX_AREA_MAX, BOX_AREA_MIN, DECISIONS


def iou(box_a, box_b) -> float:
    """IoU của 2 box [xmin, ymin, xmax, ymax] (cùng hệ toạ độ).

    - Trả 0.0 nếu một trong hai box là None / rỗng / suy biến (diện tích 0).
    - Kết quả nằm trong [0, 1].
    """
    if box_a is None or box_b is None or len(box_a) != 4 or len(box_b) != 4:
        return 0.0

    area_a = box_area_ratio(box_a)
    area_b = box_area_ratio(box_b)
    if area_a <= 0 or area_b <= 0:
        return 0.0

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    intersection = box_area_ratio(
        (max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2))
    )
    return intersection / (area_a + area_b - intersection)


def box_area_ratio(box) -> float:
    """Tỉ lệ diện tích box (0–1000) so với toàn ảnh."""
    x1, y1, x2, y2 = map(float, box)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / 1_000_000.0


def box_errors(box) -> list[str]:
    """Danh sách lỗi của một box chuẩn 0–1000 (rỗng = hợp lệ).

    Quy tắc (theo đề, Bước 5 – quy tắc 2):
      * đúng 4 số (int/float, không phải bool, không NaN)
      * 0 <= xmin < xmax <= 1000 và 0 <= ymin < ymax <= 1000
      * BOX_AREA_MIN < area_ratio < BOX_AREA_MAX
    """
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return ["box must contain exactly four coordinates"]
    if any(not isinstance(value, (int, float)) or isinstance(value, bool) for value in box):
        return ["box coordinates must be int or float, not bool"]
    if any(isinstance(value, float) and math.isnan(value) for value in box):
        return ["box coordinates must not be NaN"]

    xmin, ymin, xmax, ymax = box
    errors = []
    if not 0 <= xmin < xmax <= 1000:
        errors.append("box must satisfy 0 <= xmin < xmax <= 1000")
    if not 0 <= ymin < ymax <= 1000:
        errors.append("box must satisfy 0 <= ymin < ymax <= 1000")
    if errors:
        return errors

    if not BOX_AREA_MIN < box_area_ratio(box) < BOX_AREA_MAX:
        errors.append(f"box area ratio must be strictly between {BOX_AREA_MIN} and {BOX_AREA_MAX}")
    return errors


def prediction_errors(pred: dict) -> list[str]:
    """Kiểm tra schema + nhất quán abstain/box của 1 dòng prediction (rỗng = hợp lệ).

    Quy tắc 1: abstain == True  -> decision == "ABSTAIN", abstain_reason ∈ ABSTAIN_REASONS,
                                   box_norm1000 là None hoặc [].
    Quy tắc 2: abstain == False -> decision ∈ {APPROVE, REJECT}, abstain_reason là None,
                                   box_norm1000 hợp lệ theo box_errors().
    Cũng yêu cầu: image_id (str), category (str), latency_ms > 0, model_name (str).
    """
    errors = []
    for field in ("image_id", "category", "model_name"):
        if not isinstance(pred.get(field), str):
            errors.append(f"{field} must be a string")

    latency_ms = pred.get("latency_ms")
    if (not isinstance(latency_ms, (int, float)) or isinstance(latency_ms, bool)
            or not math.isfinite(latency_ms) or latency_ms <= 0):
        errors.append("latency_ms must be a finite positive number")

    abstain = pred.get("abstain")
    decision = pred.get("decision")
    reason = pred.get("abstain_reason")
    box = pred.get("box_norm1000")
    if abstain is True:
        if decision != "ABSTAIN":
            errors.append("abstain=True requires decision=ABSTAIN")
        if reason not in ABSTAIN_REASONS:
            errors.append("abstain=True requires a valid abstain_reason")
        if box is not None and box != []:
            errors.append("abstain=True requires an empty box_norm1000")
    elif abstain is False:
        if decision not in DECISIONS[:2]:
            errors.append("abstain=False requires decision=APPROVE or REJECT")
        if reason is not None:
            errors.append("abstain=False requires abstain_reason=None")
        errors.extend(box_errors(box))
    else:
        errors.append("abstain must be a boolean")
    return errors


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng tin cậy Wilson score cho tỉ lệ k/n. n == 0 -> (0.0, 1.0)."""
    if n == 0:
        return 0.0, 1.0
    proportion = k / n
    z_squared = z * z
    denominator = 1 + z_squared / n
    center = (proportion + z_squared / (2 * n)) / denominator
    margin = z * math.sqrt((proportion * (1 - proportion) + z_squared / (4 * n)) / n) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)
