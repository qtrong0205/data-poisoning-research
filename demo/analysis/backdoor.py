"""Logic phân tích kết quả Backdoor (không phụ thuộc Streamlit, test được độc lập).

Luồng xử lý:
    CSV bất kỳ  ->  detect_roles()  ->  standardize()  ->  summarize()  ->  biểu đồ

- detect_roles: tự đoán cột nào là rate / seed / ASR / Clean Accuracy / ... theo tên cột
  (có thể ghi đè thủ công trên giao diện nếu đoán sai).
- standardize: đưa mọi file về cùng một schema, mọi metric và rate đều ở đơn vị %.
- summarize: gộp seed thành mean ± std, nhưng CHỈ gộp trong cùng một điều kiện
  (experiment, trigger size, trigger position, ...). Không bao giờ trộn các điều kiện khác nhau.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from demo.analysis.base import AnalysisPlugin
from demo.analysis.common import normalize_column_name as norm, to_numeric_loose, tokens_of

BACKDOOR_ANALYSIS = AnalysisPlugin(
    key="backdoor",
    title="Backdoor analysis",
    description=(
        "Phân tích ASR và Clean Accuracy theo poisoning rate, trigger size/position và seed. "
        "Chỉ hiển thị những metric thực sự có trong file kết quả."
    ),
    filename_keywords=("backdoor", "e_bd", "asr"),
    metric_columns=("asr", "clean_accuracy", "accuracy", "macro_f1"),
)

# ---------------------------------------------------------------------------
# Nhận diện cột
# ---------------------------------------------------------------------------
_SYNONYMS = {
    "rate": ("poisoning_rate", "poison_rate", "rate", "poison_ratio", "poisoning_ratio",
             "injection_rate", "poison_pct", "poisoning_percent", "poison_fraction"),
    "seed": ("seed", "run_seed", "random_seed"),
    "experiment": ("experiment_id", "experiment", "exp_id", "exp", "experiment_name"),
    "trigger_size": ("trigger_size", "patch_size", "trigger_px", "trigger_side", "trigger_size_px"),
    "trigger_position": ("trigger_position", "trigger_pos", "trigger_location",
                         "patch_position", "position"),
    "target_class": ("target_class", "target_label", "target", "target_class_name",
                     "target_class_id", "target_idx"),
}
_METRIC_SYNONYMS = {
    "asr": ("asr", "attack_success_rate", "asr_percent", "asr_pct", "attack_success", "backdoor_asr"),
    "ca": ("clean_accuracy", "clean_acc", "ca", "clean_test_accuracy", "accuracy_clean",
           "test_accuracy", "accuracy", "test_acc", "acc"),
    "f1": ("macro_f1", "f1_macro", "clean_macro_f1", "f1_score", "f1", "weighted_f1", "f1_weighted"),
}
_METRIC_EXCLUDE_TOKENS = {"std", "sem", "ci", "lower", "upper", "drop", "delta", "diff", "gap",
                          "n", "count", "time", "seconds", "loss", "support", "epoch", "epochs"}
_CLASS_COLUMNS = {"class", "class_name", "class_id", "source_class", "class_label", "label_name"}
_IDENT_TOKENS = {"path", "file", "filename", "id", "uuid", "sample", "timestamp", "date",
                 "time", "checkpoint", "note", "notes", "comment", "hash", "device"}
_PER_CLASS_METRIC_TOKENS = {"accuracy", "precision", "recall", "f1", "auc", "asr",
                            "specificity", "sensitivity", "loss"}
_SEED_COUNT_NAMES = ("n_seeds", "num_seeds", "n_runs", "num_runs")

ROLE_LABELS = {
    "rate": "Poisoning rate",
    "seed": "Seed",
    "asr": "ASR",
    "ca": "Clean Accuracy",
    "f1": "F1",
}
METRIC_TITLES = {"asr": "ASR", "ca": "Clean Accuracy", "f1": "F1"}


def _strip_mean(base: str) -> str:
    if base.endswith("_mean"):
        return base[:-5]
    if base.startswith("mean_"):
        return base[5:]
    return base


def _find_metric(frame: pd.DataFrame, role: str) -> str | None:
    synonyms = _METRIC_SYNONYMS[role]
    best: tuple[int, str] | None = None
    for column in frame.columns:
        if tokens_of(column) & _METRIC_EXCLUDE_TOKENS:
            continue
        values, _ = to_numeric_loose(frame[column])
        if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
            continue
        base = _strip_mean(norm(column))
        if base in synonyms:
            rank = synonyms.index(base)
        elif role == "asr" and "asr" in tokens_of(column):
            rank = len(synonyms)
        else:
            continue
        if best is None or rank < best[0]:
            best = (rank, column)
    return best[1] if best else None


def maybe_pivot_long(frame: pd.DataFrame) -> pd.DataFrame:
    """Hỗ trợ CSV dạng long: cột `metric` + cột giá trị -> dạng wide (mỗi metric một cột)."""
    cols = {norm(c): c for c in frame.columns}
    if "metric" not in cols:
        return frame
    value = next((cols[k] for k in ("value", "score", "mean", "result") if k in cols), None)
    if value is None:
        return frame
    std = cols.get("std")
    metric = cols["metric"]
    skip = {metric, value} | ({std} if std else set())
    index = [c for c in frame.columns if c not in skip]
    wide = frame.pivot_table(index=index, columns=metric, values=value, aggfunc="first").reset_index()
    wide.columns = [str(c) for c in wide.columns]
    if std:
        wide_std = frame.pivot_table(index=index, columns=metric, values=std, aggfunc="first")
        wide_std.columns = [f"{c}_std" for c in wide_std.columns]
        wide = wide.merge(wide_std.reset_index(), on=index, how="left")
    return wide


def detect_roles(frame: pd.DataFrame) -> dict[str, str | None]:
    normal = {c: norm(c) for c in frame.columns}
    roles: dict[str, str | None] = {}
    for role, names in _SYNONYMS.items():
        roles[role] = next((c for n in names for c, nc in normal.items() if nc == n), None)
    for role in _METRIC_SYNONYMS:
        roles[role] = _find_metric(frame, role)
    roles["class"] = next((c for c in frame.columns if normal[c] in _CLASS_COLUMNS), None)
    return roles


# ---------------------------------------------------------------------------
# Chuẩn hóa
# ---------------------------------------------------------------------------
@dataclass
class BackdoorTable:
    kind: str                       # "run" | "aggregated" | "per_class"
    frame: pd.DataFrame             # đã chuẩn hóa; rate và metric đều ở đơn vị %
    roles: dict[str, str | None]
    conditions: list[str]           # các cột điều kiện thí nghiệm (đã chuẩn hóa tên)
    metrics: list[str]              # subset của asr / ca / f1 có trong file
    class_metrics: list[str] = field(default_factory=list)  # chỉ cho per_class
    input_scales: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def has_rate(self) -> bool:
        return "rate" in self.frame and self.frame["rate"].notna().any()

    @property
    def varying(self) -> list[str]:
        return [c for c in self.conditions if self.frame[c].nunique(dropna=False) > 1]

    @property
    def fixed(self) -> dict[str, object]:
        return {c: self.frame[c].dropna().iloc[0] for c in self.conditions
                if self.frame[c].nunique(dropna=False) == 1 and self.frame[c].notna().any()}


def _factor(values: pd.Series, mode: str, had_percent: bool) -> tuple[float, str]:
    """Hệ số đưa về đơn vị %, kèm thang đo của dữ liệu gốc."""
    if mode == "percent":
        return 1.0, "percent"
    if mode == "fraction":
        return 100.0, "fraction"
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if had_percent or clean.empty:
        return 1.0, "percent"
    if clean.min() >= 0 and clean.max() <= 1.0 + 1e-9:
        return 100.0, "fraction"
    return 1.0, "percent"


def _std_partner(frame: pd.DataFrame, column: str) -> str | None:
    by_norm = {norm(c): c for c in frame.columns}
    base = norm(column)
    stem = _strip_mean(base)
    for candidate in (f"{stem}_std", f"std_{stem}", f"{base}_std"):
        if candidate in by_norm:
            return by_norm[candidate]
    return None


def standardize(
    frame: pd.DataFrame,
    roles: dict[str, str | None],
    *,
    metric_scale: str = "auto",
    rate_scale: str = "auto",
) -> BackdoorTable:
    warnings: list[str] = []
    by_norm = {norm(c): c for c in frame.columns}
    out = pd.DataFrame(index=frame.index)
    used: set[str] = set()
    scales: dict[str, str] = {}
    per_class = bool(roles.get("class"))

    # --- poisoning rate (luôn đổi về %) ---
    rate_col = roles.get("rate")
    if rate_col:
        values, had_percent = to_numeric_loose(frame[rate_col])
        factor, scales["rate"] = _factor(values, rate_scale, had_percent)
        out["rate"] = pd.to_numeric(values, errors="coerce") * factor
        used.add(rate_col)
    else:
        out["rate"] = np.nan
        warnings.append("Không nhận diện được cột poisoning rate; các biểu đồ theo rate bị tắt.")

    # --- seed / experiment / trigger ---
    for role in ("seed", "experiment", "trigger_size", "trigger_position", "target_class"):
        col = roles.get(role)
        if col:
            out[role] = frame[col]
            used.add(col)
    if per_class:
        out["class"] = frame[roles["class"]]
        used.add(roles["class"])

    aggregated = False
    class_metrics: list[str] = []
    metrics: list[str] = []

    if per_class:
        # Per-class: giữ nguyên tên và thang đo gốc của từng metric.
        for col in frame.columns:
            if col in used or not (tokens_of(col) & _PER_CLASS_METRIC_TOKENS):
                continue
            values, _ = to_numeric_loose(frame[col])
            if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
                out[col] = values
                class_metrics.append(col)
                used.add(col)
        kind = "per_class"
    else:
        for metric in ("asr", "ca", "f1"):
            col = roles.get(metric)
            if not col:
                continue
            values, had_percent = to_numeric_loose(frame[col])
            factor, scales[metric] = _factor(values, metric_scale, had_percent)
            out[metric] = pd.to_numeric(values, errors="coerce") * factor
            used.add(col)
            metrics.append(metric)
            if norm(col).endswith("_mean") or norm(col).startswith("mean_"):
                aggregated = True
            partner = _std_partner(frame, col)
            if partner:
                std_values, _ = to_numeric_loose(frame[partner])
                out[f"{metric}_std"] = pd.to_numeric(std_values, errors="coerce") * factor
                used.add(partner)
        for name in _SEED_COUNT_NAMES:
            if name in by_norm:
                out["n"] = pd.to_numeric(frame[by_norm[name]], errors="coerce")
                used.add(by_norm[name])
                aggregated = True
                break
        kind = "aggregated" if aggregated else "run"
        if not metrics:
            warnings.append("Không nhận diện được cột ASR / Clean Accuracy / F1 trong file này.")

    # --- các cột điều kiện bổ sung (trigger_alpha, trigger_type, scope, ...) ---
    extras: list[str] = []
    for col in frame.columns:
        if col in used:
            continue
        name = norm(col)
        toks = tokens_of(col)
        if toks & _IDENT_TOKENS or name in out.columns:
            continue
        levels = frame[col].nunique(dropna=True)
        if not 1 <= levels <= 20:
            continue
        is_categorical = (
            pd.api.types.is_object_dtype(frame[col])
            or pd.api.types.is_string_dtype(frame[col])
            or pd.api.types.is_bool_dtype(frame[col])
        )
        is_trigger_numeric = (
            pd.api.types.is_numeric_dtype(frame[col])
            and (name.startswith("trigger_") or "alpha" in toks)
            and levels <= 12
        )
        if is_categorical or is_trigger_numeric:
            out[name] = frame[col]
            extras.append(name)

    base_conditions = [c for c in ("experiment", "trigger_size", "trigger_position", "target_class")
                       if c in out.columns]
    return BackdoorTable(
        kind=kind, frame=out, roles=roles, conditions=base_conditions + extras, metrics=metrics,
        class_metrics=class_metrics, input_scales=scales, warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Tổng hợp
# ---------------------------------------------------------------------------
def summarize(table: BackdoorTable, frame: pd.DataFrame | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Gộp seed -> mean/std trong từng điều kiện. Trả về (summary, cảnh báo)."""
    data = table.frame if frame is None else frame
    warnings: list[str] = []
    metrics = [m for m in table.metrics if m in data.columns]
    keys = [c for c in ["rate"] + table.conditions if c in data.columns]
    if data.empty or not metrics:
        return pd.DataFrame(columns=keys + metrics), warnings

    grouped = data.groupby(keys, dropna=False, sort=False)
    counts = grouped.size().values
    out = grouped[metrics].mean().reset_index()

    if table.kind == "aggregated":
        if (counts > 1).any():
            warnings.append(
                "Có nhiều dòng cho cùng một điều kiện trong file đã tổng hợp; đang lấy trung bình "
                "các dòng đó và bỏ std (không thể gộp std chính xác). Hãy kiểm tra các cột điều kiện."
            )
            for metric in metrics:
                out[f"{metric}_std"] = np.nan
            out["n"] = counts
        else:
            for metric in metrics:
                std_col = f"{metric}_std"
                out[std_col] = (
                    grouped[std_col].first().values if std_col in data.columns else np.nan
                )
            out["n"] = grouped["n"].first().values if "n" in data.columns else np.nan
    else:
        std = grouped[metrics].std(ddof=1)
        for metric in metrics:
            out[f"{metric}_std"] = std[metric].values
        out["n"] = counts
        if "seed" in data.columns and data.duplicated(keys + ["seed"], keep=False).any():
            warnings.append(
                "Có nhiều dòng trùng (cùng điều kiện và cùng seed); chúng đang được tính như các lần "
                "chạy riêng. Kiểm tra lại file nếu không mong muốn."
            )
    return out, warnings


def condition_label(column: str, value) -> str:
    if column == "trigger_size":
        match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(?:px)?\s*", str(value))
        if match:
            return f"{float(match.group(1)):g}px"
    if column in {"experiment", "trigger_position"}:
        return str(value)
    return f"{column.replace('trigger_', '')}={value}"


def add_series_label(frame: pd.DataFrame, columns: list[str], default: str = "Backdoor") -> pd.Series:
    if not columns or frame.empty:
        return pd.Series([default] * len(frame), index=frame.index, dtype=object)
    return frame[columns].apply(
        lambda row: " · ".join(condition_label(c, row[c]) for c in columns), axis=1
    )


def minimal_rate_for_asr(summary: pd.DataFrame, series: str, threshold: float) -> pd.DataFrame:
    """Rate nhỏ nhất để ASR >= ngưỡng, kèm Clean Accuracy tại điểm đó (trả lời RQ1)."""
    rows = []
    data = summary.dropna(subset=["rate", "asr"])
    for name in dict.fromkeys(data[series].tolist()):
        part = data[data[series] == name].sort_values("rate", kind="stable")
        hit = part[part["asr"] >= threshold]
        base = part[part["rate"] == 0]
        row = {"Series": name, "Rate tối thiểu (%)": np.nan, "ASR tại đó (%)": np.nan,
               "Clean Acc tại đó (%)": np.nan, "Clean Acc giảm so với rate 0 (pp)": np.nan}
        if not hit.empty:
            first = hit.iloc[0]
            row["Rate tối thiểu (%)"] = first["rate"]
            row["ASR tại đó (%)"] = first["asr"]
            if "ca" in first.index:
                row["Clean Acc tại đó (%)"] = first["ca"]
                if not base.empty and pd.notna(base.iloc[0].get("ca", np.nan)):
                    row["Clean Acc giảm so với rate 0 (pp)"] = base.iloc[0]["ca"] - first["ca"]
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Per-class
# ---------------------------------------------------------------------------
def summarize_per_class(table: BackdoorTable, frame: pd.DataFrame, metric: str) -> pd.DataFrame:
    keys = [c for c in table.conditions if c in frame.columns] + ["class"]
    grouped = frame.groupby(keys, dropna=False, sort=False)[metric]
    out = grouped.mean().reset_index()
    out["std"] = grouped.std(ddof=1).values
    out["n"] = grouped.size().values
    return out


# ---------------------------------------------------------------------------
# Tìm file
# ---------------------------------------------------------------------------
_EXCLUDE_PATH_PATTERNS = ("label_flipping", "labelflipping", "e_lf", "loss_based", "loss_filter",
                          "activation_cluster", "defense", "defence", "manifest")


def is_excluded_path(path: Path) -> bool:
    text = str(path).lower().replace("-", "_")
    return any(p in text for p in _EXCLUDE_PATH_PATTERNS)


def looks_like_backdoor_path(path: Path) -> bool:
    text = str(path).lower().replace("-", "_")
    parts = set(re.split(r"[^a-z0-9]+", text))
    return "backdoor" in text or bool(re.search(r"e_?bd\d", text)) or bool(parts & {"bd", "asr"})
