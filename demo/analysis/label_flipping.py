from __future__ import annotations

from pathlib import Path

import pandas as pd


_METRIC_TOKENS = {
    "accuracy",
    "precision",
    "recall",
    "f1",
    "loss",
    "auc",
    "asr",
    "specificity",
    "sensitivity",
    "adoption",
}
_CONDITION_COLUMNS = {
    "experiment",
    "experiment_id",
    "strategy",
    "scope",
    "dataset_scope",
    "denominator",
    "mode",
}
_NUMERIC_DIMENSIONS = {"seed", "experiment_id", "class_id"}
_MAX_DIMENSION_LEVELS = 50


def normalize_column_name(column: str) -> str:
    return "".join(character.lower() if character.isalnum() else "_" for character in column).strip("_")


def is_label_flipping_path(path: Path) -> bool:
    parts_norm = [part.lower().replace("-", "_") for part in Path(path).parts]
    if any(
        token in part
        for part in parts_norm
        for token in ("defenses", "defense", "loss_based_filtering", "activation_clustering")
    ):
        return False
    normalized = str(path).lower().replace("-", "_")
    return "label_flipping" in normalized or "labelflipping" in normalized or "e_lf" in normalized


def is_metric_column(column: str) -> bool:
    tokens = set(normalize_column_name(column).split("_"))
    return bool(tokens & _METRIC_TOKENS)


def metric_columns(frame: pd.DataFrame) -> list[str]:
    return [
        column
        for column in frame.columns
        if pd.api.types.is_numeric_dtype(frame[column])
        and is_metric_column(column)
    ]


def is_rate_column(column: str) -> bool:
    normalized = normalize_column_name(column)
    tokens = set(normalized.split("_"))
    if "effective" in tokens or "adoption" in tokens:
        return False
    return normalized in {"rate", "poisoning_rate", "poison_rate"} or (
        "poisoning" in tokens and "rate" in tokens
    )


def is_aggregated_result(frame: pd.DataFrame) -> bool:
    normalized_columns = {normalize_column_name(column) for column in frame.columns}
    has_mean = any("mean" in column.split("_") for column in normalized_columns)
    has_std = any("std" in column.split("_") for column in normalized_columns)
    has_seed_count = "n_seeds" in normalized_columns
    return has_seed_count or (has_mean and has_std)


def result_kind(frame: pd.DataFrame) -> str:
    normalized_columns = {normalize_column_name(column) for column in frame.columns}
    has_class = bool(normalized_columns & {"class", "class_name", "class_id"})
    if has_class:
        return "Per-class analysis"
    if is_aggregated_result(frame):
        return "Aggregated mean/std"
    if "seed" in normalized_columns or "run_seed" in normalized_columns:
        return "Per-run results"
    return "Experiment summary"


def is_evaluation_result(frame: pd.DataFrame) -> bool:
    return not frame.empty and bool(metric_columns(frame))


def _is_identifier(column: str) -> bool:
    normalized = normalize_column_name(column)
    if normalized in {"experiment_id", "class_id"}:
        return False
    tokens = set(normalized.split("_"))
    return bool(tokens & {"id", "sample", "path", "filename", "uuid"})


def _is_measurement_or_count(column: str) -> bool:
    normalized = normalize_column_name(column)
    tokens = set(normalized.split("_"))
    return (
        is_metric_column(column)
        or is_rate_column(column)
        or bool(tokens & {"count", "num", "samples", "support", "epoch", "effective"})
        or normalized in {"adopted_count", "n_seeds"}
    )


def _has_dimension_shape(series: pd.Series) -> bool:
    levels = series.nunique(dropna=True)
    return 1 < levels <= _MAX_DIMENSION_LEVELS


def _is_dimension_column(
    column: str, series: pd.Series, allow_rate_axis: bool = False
) -> bool:
    normalized = normalize_column_name(column)
    if _is_identifier(column):
        return False
    if is_rate_column(column):
        return allow_rate_axis and _has_dimension_shape(series)
    if _is_measurement_or_count(column):
        return False
    if not _has_dimension_shape(series):
        return False
    if normalized in _NUMERIC_DIMENSIONS:
        return True
    return (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
        or pd.api.types.is_bool_dtype(series)
    )


def x_candidates(frame: pd.DataFrame, metric: str) -> list[str]:
    return [
        column
        for column in frame.columns
        if column != metric
        and _is_dimension_column(column, frame[column], allow_rate_axis=True)
    ]


def group_candidates(frame: pd.DataFrame, x_column: str) -> list[str]:
    return [
        column
        for column in frame.columns
        if column != x_column and _is_dimension_column(column, frame[column])
    ]


def preferred_metric(columns: list[str], frame: pd.DataFrame) -> str:
    normalized = {column: normalize_column_name(column) for column in columns}
    has_class = any(
        normalize_column_name(column) in {"class", "class_name", "class_id"}
        for column in frame.columns
    )
    priorities = (
        ("f1_drop", "f1_score_poisoned", "f1_poisoned", "f1_score", "macro_f1", "f1")
        if has_class
        else ()
    ) + (
        "accuracy",
        "accuracy_mean",
        "macro_f1",
        "f1_score",
        "f1_mean",
        "weighted_f1",
        "precision",
        "recall",
        "loss",
    )
    for priority in priorities:
        for column, normalized_name in normalized.items():
            if normalized_name == priority:
                return column
    return columns[0]


def preferred_x(columns: list[str], frame: pd.DataFrame) -> str:
    priorities = ("rate", "poisoning_rate", "poison_rate")
    normalized = {column: normalize_column_name(column) for column in columns}
    for priority in priorities:
        for column, normalized_name in normalized.items():
            if normalized_name == priority:
                return column
    for column in columns:
        if normalized[column] in {"class_name", "class"}:
            return column
    return columns[0]


def preferred_group(columns: list[str], frame: pd.DataFrame, x_column: str) -> str | None:
    normalized = {column: normalize_column_name(column) for column in columns}
    if is_rate_column(x_column):
        for column, name in normalized.items():
            if name in {"seed", "run_seed"} and frame[column].nunique(dropna=True) > 1:
                return column
        for column, name in normalized.items():
            if name == "strategy" and frame[column].nunique(dropna=True) > 1:
                return column
    return None


def condition_columns(frame: pd.DataFrame) -> list[str]:
    return [
        column
        for column in frame.columns
        if normalize_column_name(column) in _CONDITION_COLUMNS
        and frame[column].nunique(dropna=True) > 1
    ]


def sort_chart_data(frame: pd.DataFrame, x_column: str, metric: str) -> pd.DataFrame:
    result = frame.copy()
    if is_rate_column(x_column):
        result[x_column] = pd.to_numeric(result[x_column], errors="coerce")
        return result.sort_values(x_column, kind="stable")
    normalized = normalize_column_name(x_column)
    if normalized in {"class", "class_name", "class_id"}:
        descending = "drop" in normalize_column_name(metric)
        return result.sort_values(metric, ascending=not descending, kind="stable")
    return result.sort_values(x_column, kind="stable")


def matching_std_column(metric: str, frame: pd.DataFrame) -> str | None:
    normalized = normalize_column_name(metric)
    candidates = []
    if normalized.endswith("_mean"):
        candidates.append(metric[:-5] + "_std")
    if normalized.endswith("_mean_pp"):
        candidates.append(metric[:-8] + "_std_pp")
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
    return None
