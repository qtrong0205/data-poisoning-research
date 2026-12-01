"""Helpers dùng chung cho các trang analysis (không phụ thuộc Streamlit)."""
from __future__ import annotations

import re

import pandas as pd


def normalize_column_name(column) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in str(column)).strip("_")


def tokens_of(column) -> set[str]:
    return {t for t in normalize_column_name(column).split("_") if t}


def to_numeric_loose(series: pd.Series) -> tuple[pd.Series, bool]:
    """Ép về số; hiểu cả chuỗi dạng "95.2%". Trả về (series, có_ký_hiệu_%)."""
    if pd.api.types.is_bool_dtype(series):
        return series, False
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float), False
    text = series.astype(str).str.strip()
    had_percent = bool(text.str.endswith("%").any())
    parsed = pd.to_numeric(text.str.rstrip("%"), errors="coerce")
    if series.notna().sum() and parsed.notna().sum() / max(series.notna().sum(), 1) >= 0.8:
        return parsed, had_percent
    return series, False


def _number_in(value):
    match = re.search(r"-?\d+(?:\.\d+)?", str(value))
    return float(match.group()) if match else None


def natural_sort(values) -> list:
    """Sắp xếp theo số nếu tất cả giá trị chứa số (8, "16px", 32), ngược lại theo chữ."""
    values = list(values)
    numbers = [_number_in(v) for v in values]
    if values and all(n is not None for n in numbers):
        return [v for _, v in sorted(zip(numbers, values), key=lambda p: p[0])]
    return sorted(values, key=str)


def scale_kind(series: pd.Series, name: str = "") -> str:
    """Đoán thang đo của một cột: "fraction" (0–1), "percent" (0–100) hay "raw"."""
    toks = tokens_of(name)
    if toks & {"loss", "drop", "delta", "diff", "gap", "pp", "count", "support", "epoch", "time"}:
        return "raw"
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return "raw"
    lo, hi = float(values.min()), float(values.max())
    if lo >= 0 and hi <= 1.0 + 1e-9:
        return "fraction"
    if lo >= 0 and hi <= 100.0 + 1e-9:
        return "percent"
    return "raw"


def axis_format(kind: str) -> dict:
    """Tham số trục Plotly tương ứng với thang đo."""
    if kind == "fraction":
        return {"tickformat": ".0%"}
    if kind == "percent":
        return {"ticksuffix": "%"}
    return {}


def format_value(value, kind: str, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "—"
    if kind == "fraction":
        return f"{value * 100:.{digits}f}%"
    if kind == "percent":
        return f"{value:.{digits}f}%"
    return f"{value:.4g}"
