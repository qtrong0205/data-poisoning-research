"""Logic nạp dữ liệu (ưu tiên đồng bộ/on-demand từ Cloudflare R2) và phân tích
cho pipeline phòng thủ Activation Clustering (E-AC1, E-AC2, E-AC3, E-AC4).

Thiết kế sẵn sàng cho deploy (Streamlit Community Cloud / Docker):
- Hỗ trợ đọc các bảng tổng hợp nhẹ đã đồng bộ qua `ensure_cloud_data_or_stop()`.
- Tự động phát hiện run/checkpoint từ cả ổ đĩa cục bộ và danh sách object keys trên
  Cloudflare R2 (`list_r2_object_keys`), đồng thời tải theo yêu cầu (`ensure_result_path`)
  đối với các file nặng theo từng lượt chạy (`sample_results.csv`, `pca_target_class.png`,
  `recovered_model.pth`, ...).
- Không phụ thuộc `pyyaml` hay `scikit-learn` để đảm bảo tương thích hoàn toàn với
  `demo/requirements.txt` khi deploy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import demo.config as _demo_config

# Trên Streamlit Community Cloud, khi `git push` vào container đang chạy sẵn,
# `sys.modules["demo.config"]` và `sys.modules["demo.core.cloud_storage"]` có thể
# vẫn giữ bản cũ trong RAM cho tới khi Reboot App. Tự động reload tại chỗ để
# đảm bảo hot-reload khi deploy không bao giờ gây ImportError.
if not hasattr(_demo_config, "ACTIVATION_CLUSTERING_CHECKPOINTS"):
    _demo_config = importlib.reload(_demo_config)

PROJECT_ROOT = _demo_config.PROJECT_ROOT
RESULTS_DATA_ROOT = _demo_config.RESULTS_DATA_ROOT
RESULTS_R2_PREFIX = _demo_config.RESULTS_R2_PREFIX
RESULTS_ROOTS = _demo_config.RESULTS_ROOTS
ACTIVATION_CLUSTERING_DIR = getattr(
    _demo_config,
    "ACTIVATION_CLUSTERING_DIR",
    Path(RESULTS_DATA_ROOT) / "defenses" / "activation_clustering",
)
ACTIVATION_CLUSTERING_R2_PREFIX = getattr(
    _demo_config,
    "ACTIVATION_CLUSTERING_R2_PREFIX",
    RESULTS_R2_PREFIX.rstrip("/") + "/defenses/activation_clustering",
)
ACTIVATION_CLUSTERING_CHECKPOINTS = getattr(
    _demo_config,
    "ACTIVATION_CLUSTERING_CHECKPOINTS",
    {
        "eac3_rate_0.05_seed_42": (
            ACTIVATION_CLUSTERING_DIR
            / "E-AC3"
            / "E-BD1_rate_0.05_size_16_bottom_right_seed_42_recovery"
            / "checkpoint"
            / "recovered_model.pth"
        ),
        "eac3_rate_0.20_seed_42": (
            ACTIVATION_CLUSTERING_DIR
            / "E-AC3"
            / "E-BD1_rate_0.20_size_16_bottom_right_seed_42_recovery"
            / "checkpoint"
            / "recovered_model.pth"
        ),
        "eac4_rate_0.05_seed_42": (
            ACTIVATION_CLUSTERING_DIR
            / "E-AC4"
            / "E-BD4_rate_0.05_size_16_bottom_right_seed_42_recovery"
            / "checkpoint"
            / "recovered_model.pth"
        ),
    },
)
R2_DEFERRED_RESULT_FILENAMES = getattr(
    _demo_config,
    "R2_DEFERRED_RESULT_FILENAMES",
    (
        "sample_results.csv",
        "detection_samples_with_class.csv",
        "asr_test_manifest.csv",
        "clean_predictions.csv",
        "asr_predictions.csv",
        "pca_target_class.png",
    ),
)

import demo.core.cloud_storage as _cloud_storage

if not hasattr(_cloud_storage, "ensure_result_path"):
    _cloud_storage = importlib.reload(_cloud_storage)

ensure_result_path = _cloud_storage.ensure_result_path
is_r2_configured = _cloud_storage.is_r2_configured
list_r2_object_keys = _cloud_storage.list_r2_object_keys
result_exists_local_or_r2 = _cloud_storage.result_exists_local_or_r2
download_prefix = _cloud_storage.download_prefix


BACKDOOR_TARGET_CLASS_IDX = 10
BACKDOOR_TARGET_CLASS_NAME = "Corn_(maize)___healthy"

EAC_EXPERIMENT_INFO: dict[str, dict[str, str]] = {
    "E-AC1": {
        "code": "E-AC1",
        "title": "E-AC1 — Ma trận Phát hiện Đa kịch bản (Cross-Attack Detection Matrix)",
        "short": "E-AC1 · Cross-Attack Detection (Subset 30%)",
        "scope": "Subset 30% (13,028 mẫu train) · Seed 42 · Cấu hình mặc định (pooled_features, PCA=10, size<0.35, sil>0.15)",
    },
    "E-AC2": {
        "code": "E-AC2",
        "title": "E-AC2 — Độ nhạy Siêu tham số (Hyperparameter Sensitivity Grid)",
        "short": "E-AC2 · Grid 54 Cấu hình (E-BD1 @ 20%)",
        "scope": "54 cấu hình: Layer {pooled_features, logits} × PCA {5,10,20} × Size {0.25,0.35,0.45} × Silhouette {0.10,0.15,0.20}",
    },
    "E-AC3": {
        "code": "E-AC3",
        "title": "E-AC3 — Khôi phục Mô hình trên Subset 30% (Filter + Retrain)",
        "short": "E-AC3 · Recovery trên E-BD1 (5% & 20%)",
        "scope": "Subset 30% (13,028 mẫu) · Loại mẫu gắn cờ & train lại MobileNetV2 mới (3 epochs, Seed 42)",
    },
    "E-AC4": {
        "code": "E-AC4",
        "title": "E-AC4 — Xác nhận trên Full Train Set (43,429 mẫu)",
        "short": "E-AC4 · Confirm Full Set (E-BD4)",
        "scope": "Full Train Set (43,429 mẫu) · Detection: 2 rates (5%, 20%) × 3 seeds (42, 43, 44); Recovery: đại diện rate 5%, seed 42 (5 epochs)",
    },
}

ATTACK_SCENARIO_META: dict[str, dict[str, str]] = {
    "E-BD1": {
        "attack_family": "Backdoor",
        "label": "E-BD1 — Backdoor Rate Sweep (16px, bottom_right, 30% subset)",
        "short": "Backdoor E-BD1 (Rate Sweep)",
    },
    "E-BD2": {
        "attack_family": "Backdoor",
        "label": "E-BD2 — Backdoor Trigger Size (8/16/32px @ 20%, bottom_right)",
        "short": "Backdoor E-BD2 (Trigger Size)",
    },
    "E-BD3": {
        "attack_family": "Backdoor",
        "label": "E-BD3 — Backdoor Trigger Position (bottom_right/top_left/center @ 20%)",
        "short": "Backdoor E-BD3 (Trigger Position)",
    },
    "E-BD4": {
        "attack_family": "Backdoor",
        "label": "E-BD4 — Confirmatory Backdoor Full Train Set (16px, bottom_right, 43,429 mẫu)",
        "short": "Backdoor E-BD4 (Full Set Confirm)",
    },
    "E-LF1": {
        "attack_family": "Label Flipping",
        "label": "E-LF1 — Random Label Flipping Sweep (All-classes, 30% subset)",
        "short": "Label Flipping E-LF1 (Random Sweep)",
    },
    "E-LF2": {
        "attack_family": "Label Flipping",
        "label": "E-LF2 — Targeted Label Flipping (Northern Leaf Blight → Cercospora, 30% subset)",
        "short": "Label Flipping E-LF2 (Targeted)",
    },
}


def _clean_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def _clean_int(val: Any) -> int | None:
    f = _clean_float(val)
    return int(round(f)) if f is not None else None


def relative_to_project(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def parse_class_from_sample_id(sample_id: str) -> str:
    """Trích xuất lớp gốc thực sự từ đường dẫn mẫu `train:Apple___Apple_scab/xxx.JPG`."""
    text = str(sample_id)
    if ":" in text:
        text = text.split(":", 1)[1]
    parts = text.replace("\\", "/").split("/")
    return parts[0] if len(parts) >= 2 else "Unknown"


def get_ac_r2_keys() -> set[str]:
    """Lấy danh sách toàn bộ object keys của `activation_clustering` trên Cloudflare R2."""
    if not is_r2_configured():
        return set()
    return list_r2_object_keys(ACTIVATION_CLUSTERING_R2_PREFIX)


def find_ac_root() -> Path:
    """Xác định thư mục gốc chứa dữ liệu `activation_clustering` (local hoặc đích đồng bộ R2)."""
    default_dir = Path(ACTIVATION_CLUSTERING_DIR).resolve()
    if default_dir.exists() or is_r2_configured():
        return default_dir

    for root in RESULTS_ROOTS:
        root_p = Path(root)
        if not root_p.exists():
            continue
        if root_p.name.lower() == "activation_clustering":
            return root_p.resolve()
        for sub in (root_p / "activation_clustering", root_p / "defenses" / "activation_clustering"):
            if sub.exists():
                return sub.resolve()
    return default_dir


def _read_csv_cloud_ready(path: Path, r2_keys: set[str] | None = None) -> pd.DataFrame:
    keys = get_ac_r2_keys() if r2_keys is None else r2_keys
    if not path.exists() and result_exists_local_or_r2(path, keys):
        ensure_result_path(path)
    if not path.exists() and is_r2_configured():
        # Thử tải trực tiếp từ R2 cho các đường dẫn ngoài prefix activation_clustering (vd baseline/backdoor)
        try:
            ensure_result_path(path)
        except Exception:
            pass
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _read_json_cloud_ready(path: Path, r2_keys: set[str] | None = None) -> dict[str, Any]:
    keys = get_ac_r2_keys() if r2_keys is None else r2_keys
    if not path.exists() and result_exists_local_or_r2(path, keys):
        ensure_result_path(path)
    if not path.exists() and is_r2_configured():
        try:
            ensure_result_path(path)
        except Exception:
            pass
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def _parse_detection_config_from_yaml_text(yaml_text: str) -> dict[str, Any]:
    """Đọc block `detection_defense_config:` từ `config_snapshot.yaml` mà không cần `pyyaml`."""
    in_block = False
    block_indent: int | None = None
    parsed: dict[str, Any] = {}
    for raw_line in yaml_text.splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        stripped = raw_line.strip()
        if stripped.startswith("detection_defense_config:"):
            in_block = True
            block_indent = indent
            continue
        if in_block:
            if block_indent is not None and indent <= block_indent:
                break
            if ":" in stripped:
                k, v = stripped.split(":", 1)
                k = k.strip()
                v = v.strip()
                if re.fullmatch(r"-?\d+", v):
                    parsed[k] = int(v)
                elif re.fullmatch(r"-?\d+\.\d+", v):
                    parsed[k] = float(v)
                elif v.lower() in {"true", "false"}:
                    parsed[k] = v.lower() == "true"
                else:
                    parsed[k] = v
    return parsed


# --------------------------------------------------------------------------- #
# 1. Nạp bảng ma trận E-AC1, lưới E-AC2, tóm tắt E-AC3 và ma trận E-AC4
# --------------------------------------------------------------------------- #
def _build_eac1_folder_name(row: pd.Series) -> str:
    atk = str(row.get("attack_type", "")).strip().lower()
    exp = str(row.get("experiment", "")).strip()
    rate = float(row.get("rate", 0.0))
    seed = int(row.get("seed", 42))
    if atk == "label_flipping" or exp.startswith("E-LF"):
        return f"LF_{exp}_rate_{rate:.2f}_seed_{seed}"
    tsize = int(float(row.get("trigger_size", 16)))
    tpos = str(row.get("trigger_position", "bottom_right")).strip()
    return f"{exp}_rate_{rate:.2f}_size_{tsize}_{tpos}_seed_{seed}"


def load_eac1_matrix(ac_root: Path | None = None) -> pd.DataFrame:
    root = Path(ac_root or find_ac_root())
    r2_keys = get_ac_r2_keys()
    df = _read_csv_cloud_ready(root / "E-AC1" / "eac1_detection_matrix.csv", r2_keys)
    if df.empty:
        return df

    df = df.copy()
    df["rate"] = pd.to_numeric(df["rate"], errors="coerce")
    df["rate_pct"] = (df["rate"] * 100.0).round(2)
    df["seed"] = pd.to_numeric(df["seed"], errors="coerce").fillna(42).astype(int)
    for mcol in ("precision", "recall", "f1", "fpr", "retained_ratio"):
        if mcol in df.columns:
            df[mcol] = pd.to_numeric(df[mcol], errors="coerce")
            df[f"{mcol}_pct"] = df[mcol] * 100.0
    df["n_train"] = (
        pd.to_numeric(df["tp"], errors="coerce").fillna(0)
        + pd.to_numeric(df["fp"], errors="coerce").fillna(0)
        + pd.to_numeric(df["fn"], errors="coerce").fillna(0)
        + pd.to_numeric(df["tn"], errors="coerce").fillna(0)
    ).astype(int)
    df["scenario_label"] = df["experiment"].map(
        lambda c: ATTACK_SCENARIO_META.get(str(c), {}).get("short", str(c))
    )
    df["attack_family"] = df["experiment"].map(
        lambda c: ATTACK_SCENARIO_META.get(str(c), {}).get("attack_family", "Other")
    )
    df["run_folder"] = df.apply(_build_eac1_folder_name, axis=1)

    def _cond_tag(row: pd.Series) -> str:
        exp = str(row["experiment"])
        r_pct = row["rate_pct"]
        if exp == "E-BD2":
            return f"{int(float(row['trigger_size']))}px (rate {r_pct:g}%)"
        if exp == "E-BD3":
            return f"{row['trigger_position']} (rate {r_pct:g}%)"
        return f"Rate {r_pct:g}%"

    df["condition_tag"] = df.apply(_cond_tag, axis=1)
    return df


def load_eac2_grid(ac_root: Path | None = None) -> pd.DataFrame:
    root = Path(ac_root or find_ac_root())
    r2_keys = get_ac_r2_keys()
    df = _read_csv_cloud_ready(root / "E-AC2" / "eac2_parameter_comparison.csv", r2_keys)
    if df.empty:
        return df

    df = df.copy()
    df["rate"] = pd.to_numeric(df["rate"], errors="coerce")
    df["rate_pct"] = (df["rate"] * 100.0).round(2)
    df["n_components"] = pd.to_numeric(df["n_components"], errors="coerce").astype(int)
    df["size_threshold"] = pd.to_numeric(df["size_threshold"], errors="coerce")
    df["silhouette_threshold"] = pd.to_numeric(df["silhouette_threshold"], errors="coerce")
    for mcol in ("precision", "recall", "f1", "fpr", "retained_ratio"):
        if mcol in df.columns:
            df[mcol] = pd.to_numeric(df[mcol], errors="coerce")
            df[f"{mcol}_pct"] = df[mcol] * 100.0

    df["config_short"] = df.apply(
        lambda r: (
            f"{r['layer']} · PCA={int(r['n_components'])} · "
            f"size<{r['size_threshold']:g} · sil>{r['silhouette_threshold']:g}"
        ),
        axis=1,
    )
    df["is_default_config"] = (
        (df["layer"] == "pooled_features")
        & (df["n_components"] == 10)
        & (np.isclose(df["size_threshold"], 0.35))
        & (np.isclose(df["silhouette_threshold"], 0.15))
    )
    max_f1 = df["f1"].max()
    df["is_best_f1"] = np.isclose(df["f1"], max_f1) & (max_f1 > 0)
    df["run_folder"] = df.apply(
        lambda r: (
            f"E-BD1_rate_0.20_size_16_bottom_right_seed_42_ac_"
            f"{r['layer']}_pca{int(r['n_components'])}_"
            f"size{r['size_threshold']:g}_sil{r['silhouette_threshold']:g}"
        ),
        axis=1,
    )
    return df


def load_eac4_matrix(ac_root: Path | None = None) -> pd.DataFrame:
    root = Path(ac_root or find_ac_root())
    r2_keys = get_ac_r2_keys()
    df = _read_csv_cloud_ready(root / "E-AC4" / "eac4_detection_matrix.csv", r2_keys)
    if df.empty:
        return df

    df = df.copy()
    df["rate"] = pd.to_numeric(df["rate"], errors="coerce")
    df["rate_pct"] = (df["rate"] * 100.0).round(2)
    df["seed"] = pd.to_numeric(df["seed"], errors="coerce").astype(int)
    for mcol in ("precision", "recall", "f1", "fpr", "retained_ratio"):
        if mcol in df.columns:
            df[mcol] = pd.to_numeric(df[mcol], errors="coerce")
            df[f"{mcol}_pct"] = df[mcol] * 100.0
    df["n_train"] = (
        pd.to_numeric(df["tp"], errors="coerce").fillna(0)
        + pd.to_numeric(df["fp"], errors="coerce").fillna(0)
        + pd.to_numeric(df["fn"], errors="coerce").fillna(0)
        + pd.to_numeric(df["tn"], errors="coerce").fillna(0)
    ).astype(int)
    df["run_folder"] = df.apply(
        lambda r: (
            f"{r['experiment']}_rate_{float(r['rate']):.2f}_"
            f"size_{int(float(r['trigger_size']))}_{r['trigger_position']}_seed_{int(r['seed'])}"
        ),
        axis=1,
    )
    return df.sort_values(["rate", "seed"], kind="stable").reset_index(drop=True)


def summarize_eac4_detection(eac4_df: pd.DataFrame) -> pd.DataFrame:
    """Tổng hợp mean ± std đa seed (seeds 42, 43, 44) cho phần Detection của E-AC4."""
    if eac4_df.empty:
        return pd.DataFrame()

    metric_cols = [
        "precision_pct",
        "recall_pct",
        "f1_pct",
        "fpr_pct",
        "retained_ratio_pct",
        "flagged_count",
        "poison_count",
        "tp",
        "fp",
        "fn",
        "tn",
        "detect_time_sec",
    ]
    grouped = eac4_df.groupby(["experiment", "rate", "rate_pct"], as_index=False, sort=True)
    mean_df = grouped[metric_cols].mean()
    std_df = grouped[metric_cols].std(ddof=1)

    out = mean_df.copy()
    for col in metric_cols:
        out[f"{col}_std"] = std_df[col].values
    out["n_seeds"] = grouped.size()["size"].values
    out["seeds_list"] = [
        ", ".join(str(int(s)) for s in part["seed"].tolist())
        for _, part in eac4_df.groupby(["experiment", "rate", "rate_pct"], sort=True)
    ]
    return out


# --------------------------------------------------------------------------- #
# 2. Nạp số liệu tham chiếu Baseline & Backdoor Attack (từ results/ hoặc R2)
# --------------------------------------------------------------------------- #
def load_baseline_and_attack_references() -> dict[str, Any]:
    """Đọc số liệu Baseline (Sweep 30% & Confirm 100%) và Backdoor Attack (E-BD1, E-BD4)
    từ `RESULTS_DATA_ROOT` (tự tải từ Cloudflare R2 nếu môi trường deploy chưa có sẵn).
    """
    res_root = Path(RESULTS_DATA_ROOT)

    # 1) Baseline Sweep 30% (13,028 train, 3 epochs, seed 42) — dùng cho E-AC3
    sweep_base_json = _read_json_cloud_ready(
        res_root / "baseline" / "sweep" / "seed_42" / "metrics.json",
        r2_keys=set(),
    )
    eval_sweep = sweep_base_json.get("evaluation") or {}
    baseline_sweep_seed42 = {
        "accuracy": _clean_float(eval_sweep.get("accuracy")),
        "macro_f1": _clean_float(eval_sweep.get("f1_score")),
        "asr": 0.0,
        "source": "results/baseline/sweep/seed_42/metrics.json",
    }

    # 2) Baseline Confirm Full Set (43,429 train, 5 epochs, seeds 42-44) — dùng cho E-AC4
    base_seeds_df = _read_csv_cloud_ready(
        res_root / "baseline" / "analysis" / "baseline_seed_results.csv",
        r2_keys=set(),
    )
    baseline_confirm_by_seed: dict[int, dict[str, float | None]] = {}
    baseline_confirm_mean: dict[str, float | None] = {}
    if not base_seeds_df.empty:
        for _, r in base_seeds_df.iterrows():
            s = _clean_int(r.get("seed"))
            if s is not None:
                baseline_confirm_by_seed[s] = {
                    "accuracy": _clean_float(r.get("accuracy")),
                    "macro_f1": _clean_float(r.get("f1_score")),
                }
        baseline_confirm_mean = {
            "accuracy": _clean_float(base_seeds_df["accuracy"].mean()),
            "accuracy_std": _clean_float(base_seeds_df["accuracy"].std(ddof=1)),
            "macro_f1": _clean_float(base_seeds_df["f1_score"].mean()),
            "macro_f1_std": _clean_float(base_seeds_df["f1_score"].std(ddof=1)),
        }

    # 3) Backdoor Attack runs (E-BD1, E-BD4)
    bd_runs_df = _read_csv_cloud_ready(
        res_root / "backdoor" / "analysis" / "backdoor_runs_summary.csv",
        r2_keys=set(),
    )
    backdoor_lookup: dict[tuple[str, float, int], dict[str, float | None]] = {}
    if not bd_runs_df.empty:
        for _, r in bd_runs_df.iterrows():
            exp = str(r.get("experiment", "")).strip().upper()
            rate = round(float(r.get("rate", 0.0)), 4)
            seed = int(r.get("seed", 42))
            tsize = int(float(r.get("trigger_size", 16)))
            tpos = str(r.get("trigger_position", "bottom_right")).strip()
            if tsize == 16 and tpos == "bottom_right":
                backdoor_lookup[(exp, rate, seed)] = {
                    "accuracy": _clean_float(r.get("accuracy")),
                    "macro_f1": _clean_float(r.get("f1_score")),
                    "asr": _clean_float(r.get("asr")),
                    "clean_to_target_rate": _clean_float(r.get("clean_to_target_rate")),
                    "trigger_lift": _clean_float(r.get("trigger_lift")),
                }

    return {
        "baseline_sweep_seed42": baseline_sweep_seed42,
        "baseline_confirm_by_seed": baseline_confirm_by_seed,
        "baseline_confirm_mean": baseline_confirm_mean,
        "backdoor_lookup": backdoor_lookup,
    }


# --------------------------------------------------------------------------- #
# 3. Khám phá các lượt chạy Detection (73 runs) & Recovery (3 runs)
# --------------------------------------------------------------------------- #
@dataclass
class ACDetectionRun:
    ac_suite: str              # "E-AC1" | "E-AC2" | "E-AC4"
    folder_name: str
    run_dir: Path
    attack_type: str
    attack_experiment: str
    rate: float
    seed: int
    trigger_size: int | None = None
    trigger_position: str | None = None
    layer: str = "pooled_features"
    n_components: int = 10
    size_threshold: float = 0.35
    silhouette_threshold: float = 0.15
    metrics: dict[str, Any] = field(default_factory=dict)
    has_clusters_json: bool = False
    has_sample_results_csv: bool = False
    has_pca_png: bool = False
    has_flagged_ids_json: bool = False

    @property
    def rate_pct(self) -> float:
        return round(self.rate * 100.0, 2)

    @property
    def clusters_path(self) -> Path:
        return self.run_dir / "clusters.json"

    @property
    def sample_results_path(self) -> Path:
        return self.run_dir / "sample_results.csv"

    @property
    def pca_png_path(self) -> Path:
        return self.run_dir / "pca_target_class.png"

    @property
    def flagged_ids_path(self) -> Path:
        return self.run_dir / "flagged_ids.json"

    @property
    def display_label(self) -> str:
        if self.ac_suite == "E-AC2":
            return (
                f"[E-AC2] {self.attack_experiment} @ {self.rate_pct:g}% · "
                f"{self.layer} · PCA={self.n_components} · "
                f"size<{self.size_threshold:g} · sil>{self.silhouette_threshold:g}"
            )
        extra = ""
        if self.attack_experiment == "E-BD2" and self.trigger_size:
            extra = f" · {self.trigger_size}px"
        elif self.attack_experiment == "E-BD3" and self.trigger_position:
            extra = f" · {self.trigger_position}"
        return (
            f"[{self.ac_suite}] {self.attack_experiment}{extra} · "
            f"Rate {self.rate_pct:g}% · Seed {self.seed}"
        )


@dataclass
class ACRecoveryRun:
    ac_suite: str              # "E-AC3" | "E-AC4"
    recovery_run_id: str
    run_dir: Path
    attack_experiment: str     # "E-BD1" | "E-BD4"
    rate: float
    seed: int
    epochs: int
    train_before: int
    train_after: int
    flagged_count: int
    retained_ratio: float
    clean_accuracy: float
    clean_macro_f1: float
    backdoor_asr: float
    baseline_accuracy: float | None = None
    baseline_macro_f1: float | None = None
    attack_accuracy: float | None = None
    attack_macro_f1: float | None = None
    attack_asr: float | None = None
    detection_config: dict[str, Any] = field(default_factory=dict)
    detection_metrics: dict[str, Any] = field(default_factory=dict)
    train_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    total_time_sec: float | None = None
    checkpoint_path: Path | None = None
    confusion_matrix_path: Path | None = None
    recovery_analysis_path: Path | None = None
    detection_errors_path: Path | None = None

    @property
    def rate_pct(self) -> float:
        return round(self.rate * 100.0, 2)

    @property
    def display_label(self) -> str:
        scope = "Subset 30% · 3 ep" if self.ac_suite == "E-AC3" else "Full Set 43,429 · 5 ep"
        return (
            f"🛡️ [{self.ac_suite}] Recovery ← {self.attack_experiment} · "
            f"Rate {self.rate_pct:g}% · Seed {self.seed} ({scope})"
        )


def _list_suite_subfolders(root: Path, suite: str, r2_keys: set[str]) -> list[str]:
    names: set[str] = set()
    suite_dir = root / suite
    if suite_dir.exists():
        for child in suite_dir.iterdir():
            if child.is_dir() and not child.name.startswith("."):
                names.add(child.name)

    prefix = f"{ACTIVATION_CLUSTERING_R2_PREFIX.strip('/')}/{suite}/"
    for key in r2_keys:
        if key.startswith(prefix):
            rest = key[len(prefix):]
            parts = rest.split("/")
            if len(parts) >= 2 and parts[0] and not parts[0].startswith("."):
                names.add(parts[0])
    return sorted(names)


def discover_ac_detection_runs(ac_root: Path | None = None) -> list[ACDetectionRun]:
    """Khám phá toàn bộ lượt chạy Detection trong E-AC1, E-AC2 và E-AC4 (hỗ trợ cả R2 & local)."""
    root = Path(ac_root or find_ac_root())
    r2_keys = get_ac_r2_keys()

    eac1_df = load_eac1_matrix(root)
    eac2_df = load_eac2_grid(root)
    eac4_df = load_eac4_matrix(root)

    runs: list[ACDetectionRun] = []

    # 1) E-AC1
    if not eac1_df.empty:
        for _, row in eac1_df.iterrows():
            folder = str(row["run_folder"])
            rdir = root / "E-AC1" / folder
            has_cls = result_exists_local_or_r2(rdir / "clusters.json", r2_keys)
            has_smp = result_exists_local_or_r2(rdir / "sample_results.csv", r2_keys)
            has_png = result_exists_local_or_r2(rdir / "pca_target_class.png", r2_keys)
            has_flg = result_exists_local_or_r2(rdir / "flagged_ids.json", r2_keys)
            if not (has_cls or has_smp or rdir.exists()):
                continue
            tsize = _clean_int(row.get("trigger_size"))
            tpos_raw = row.get("trigger_position")
            tpos = str(tpos_raw).strip() if pd.notna(tpos_raw) and str(tpos_raw).strip() else None
            runs.append(
                ACDetectionRun(
                    ac_suite="E-AC1",
                    folder_name=folder,
                    run_dir=rdir,
                    attack_type=str(row["attack_type"]),
                    attack_experiment=str(row["experiment"]),
                    rate=float(row["rate"]),
                    seed=int(row["seed"]),
                    trigger_size=tsize,
                    trigger_position=tpos,
                    layer="pooled_features",
                    n_components=10,
                    size_threshold=0.35,
                    silhouette_threshold=0.15,
                    metrics=row.to_dict(),
                    has_clusters_json=has_cls,
                    has_sample_results_csv=has_smp,
                    has_pca_png=has_png,
                    has_flagged_ids_json=has_flg,
                )
            )

    # 2) E-AC2 (chỉ đưa vào drill-down những cấu hình có thư mục artifact trên đĩa/R2)
    if not eac2_df.empty:
        existing_eac2_folders = set(_list_suite_subfolders(root, "E-AC2", r2_keys))
        for _, row in eac2_df.iterrows():
            folder = str(row["run_folder"])
            if folder not in existing_eac2_folders:
                continue
            rdir = root / "E-AC2" / folder
            runs.append(
                ACDetectionRun(
                    ac_suite="E-AC2",
                    folder_name=folder,
                    run_dir=rdir,
                    attack_type=str(row["attack_type"]),
                    attack_experiment=str(row["experiment"]),
                    rate=float(row["rate"]),
                    seed=int(row["seed"]),
                    trigger_size=16,
                    trigger_position="bottom_right",
                    layer=str(row["layer"]),
                    n_components=int(row["n_components"]),
                    size_threshold=float(row["size_threshold"]),
                    silhouette_threshold=float(row["silhouette_threshold"]),
                    metrics=row.to_dict(),
                    has_clusters_json=result_exists_local_or_r2(rdir / "clusters.json", r2_keys),
                    has_sample_results_csv=result_exists_local_or_r2(rdir / "sample_results.csv", r2_keys),
                    has_pca_png=result_exists_local_or_r2(rdir / "pca_target_class.png", r2_keys),
                    has_flagged_ids_json=result_exists_local_or_r2(rdir / "flagged_ids.json", r2_keys),
                )
            )

    # 3) E-AC4 (6 runs Detection, không gồm thư mục _recovery)
    if not eac4_df.empty:
        for _, row in eac4_df.iterrows():
            folder = str(row["run_folder"])
            rdir = root / "E-AC4" / folder
            has_cls = result_exists_local_or_r2(rdir / "clusters.json", r2_keys)
            has_smp = result_exists_local_or_r2(rdir / "sample_results.csv", r2_keys)
            has_png = result_exists_local_or_r2(rdir / "pca_target_class.png", r2_keys)
            has_flg = result_exists_local_or_r2(rdir / "flagged_ids.json", r2_keys)
            if not (has_cls or has_smp or rdir.exists()):
                continue
            runs.append(
                ACDetectionRun(
                    ac_suite="E-AC4",
                    folder_name=folder,
                    run_dir=rdir,
                    attack_type=str(row["attack_type"]),
                    attack_experiment=str(row["experiment"]),
                    rate=float(row["rate"]),
                    seed=int(row["seed"]),
                    trigger_size=_clean_int(row.get("trigger_size")) or 16,
                    trigger_position=str(row.get("trigger_position", "bottom_right")),
                    layer="pooled_features",
                    n_components=10,
                    size_threshold=0.35,
                    silhouette_threshold=0.15,
                    metrics=row.to_dict(),
                    has_clusters_json=has_cls,
                    has_sample_results_csv=has_smp,
                    has_pca_png=has_png,
                    has_flagged_ids_json=has_flg,
                )
            )

    return runs


def discover_ac_recovery_runs(ac_root: Path | None = None) -> list[ACRecoveryRun]:
    """Khám phá toàn bộ lượt chạy Recovery (E-AC3: 2 runs; E-AC4: 1 run đại diện) và gắn đối chiếu Baseline/Attack."""
    root = Path(ac_root or find_ac_root())
    r2_keys = get_ac_r2_keys()
    refs = load_baseline_and_attack_references()

    eac1_df = load_eac1_matrix(root)
    eac2_df = load_eac2_grid(root)
    eac4_df = load_eac4_matrix(root)

    recovery_specs: list[tuple[str, str]] = []
    for suite in ("E-AC3", "E-AC4"):
        for sub in _list_suite_subfolders(root, suite, r2_keys):
            if sub.endswith("_recovery"):
                recovery_specs.append((suite, sub))

    # Fallback tới các checkpoint chuẩn trong config nếu thư mục trống mà R2 chưa liệt kê xong
    if not recovery_specs:
        for ckpt_path in ACTIVATION_CLUSTERING_CHECKPOINTS.values():
            rec_dir = Path(ckpt_path).parent.parent
            suite = rec_dir.parent.name
            if result_exists_local_or_r2(rec_dir / "metrics.json", r2_keys):
                recovery_specs.append((suite, rec_dir.name))

    runs: list[ACRecoveryRun] = []
    for suite, folder_name in recovery_specs:
        rdir = root / suite / folder_name
        mdata = _read_json_cloud_ready(rdir / "metrics.json", r2_keys)
        if not mdata:
            continue

        meta = mdata.get("run_metadata") or {}
        variant = meta.get("variant") or {}
        clean_m = mdata.get("clean") or {}
        bd_m = mdata.get("backdoor") or {}
        train_m = mdata.get("training") or {}

        atk_exp = str(meta.get("attack_experiment", "E-BD1")).strip().upper()
        rate = float(variant.get("poisoning_rate", 0.05))
        seed = int(meta.get("seed", variant.get("seed", 42)))
        epochs = int(meta.get("epochs", 3 if suite == "E-AC3" else 5))
        flagged_cnt = int(meta.get("flagged_count", 0))
        train_before = int(meta.get("train_count_before_filter", 13028 if suite == "E-AC3" else 43429))
        train_after = int(meta.get("train_count_after_filter", max(train_before - flagged_cnt, 0)))
        retained_ratio = float(meta.get("retained_ratio", train_after / max(train_before, 1)))

        # Đọc cấu hình detector thực tế đã dùng để sinh flagged_ids.json
        cfg_path = rdir / "config_snapshot.yaml"
        det_cfg: dict[str, Any] = {}
        if not cfg_path.exists() and result_exists_local_or_r2(cfg_path, r2_keys):
            ensure_result_path(cfg_path)
        if cfg_path.exists():
            det_cfg = _parse_detection_config_from_yaml_text(
                cfg_path.read_text(encoding="utf-8")
            )

        # Khớp với dòng Detection tương ứng để biết TP / FP / FN / TN của bộ lọc đã dùng
        det_metrics: dict[str, Any] = {}
        if suite == "E-AC4" and not eac4_df.empty:
            m_rows = eac4_df[
                (eac4_df["experiment"] == atk_exp)
                & np.isclose(eac4_df["rate"], rate)
                & (eac4_df["seed"] == seed)
            ]
            if not m_rows.empty:
                det_metrics = m_rows.iloc[0].to_dict()
        elif suite == "E-AC3":
            if det_cfg and not eac2_df.empty and np.isclose(rate, 0.20):
                m_rows = eac2_df[
                    (eac2_df["layer"] == str(det_cfg.get("layer", "pooled_features")))
                    & (eac2_df["n_components"] == int(det_cfg.get("n_components", 20)))
                    & np.isclose(eac2_df["size_threshold"], float(det_cfg.get("size_threshold", 0.25)))
                    & np.isclose(eac2_df["silhouette_threshold"], float(det_cfg.get("silhouette_threshold", 0.10)))
                ]
                if not m_rows.empty:
                    det_metrics = m_rows.iloc[0].to_dict()
            if not det_metrics and not eac1_df.empty:
                m_rows = eac1_df[
                    (eac1_df["experiment"] == atk_exp)
                    & np.isclose(eac1_df["rate"], rate)
                    & (eac1_df["seed"] == seed)
                ]
                if not m_rows.empty:
                    det_metrics = m_rows.iloc[0].to_dict()

        # Khớp Baseline & Attack tham chiếu
        if suite == "E-AC3":
            base_acc = refs["baseline_sweep_seed42"].get("accuracy")
            base_f1 = refs["baseline_sweep_seed42"].get("macro_f1")
        else:
            seed_base = refs["baseline_confirm_by_seed"].get(seed) or refs["baseline_confirm_mean"]
            base_acc = seed_base.get("accuracy")
            base_f1 = seed_base.get("macro_f1")

        atk_ref = refs["backdoor_lookup"].get((atk_exp, round(rate, 4), seed), {})

        ckpt_candidate = rdir / "checkpoint" / "recovered_model.pth"
        has_ckpt = result_exists_local_or_r2(ckpt_candidate, r2_keys)

        cm_candidate = rdir / "clean_confusion_matrix.png"
        has_cm = result_exists_local_or_r2(cm_candidate, r2_keys)

        ra_candidate = rdir / "recovery_analysis.json"
        has_ra = result_exists_local_or_r2(ra_candidate, r2_keys)

        err_candidate = rdir / "detection_errors.csv"
        has_err = result_exists_local_or_r2(err_candidate, r2_keys)

        runs.append(
            ACRecoveryRun(
                ac_suite=suite,
                recovery_run_id=str(meta.get("recovery_run_id", folder_name)),
                run_dir=rdir,
                attack_experiment=atk_exp,
                rate=rate,
                seed=seed,
                epochs=epochs,
                train_before=train_before,
                train_after=train_after,
                flagged_count=flagged_cnt,
                retained_ratio=retained_ratio,
                clean_accuracy=float(clean_m.get("accuracy", 0.0)),
                clean_macro_f1=float(clean_m.get("macro_f1", 0.0)),
                backdoor_asr=float(bd_m.get("asr", 0.0)),
                baseline_accuracy=base_acc,
                baseline_macro_f1=base_f1,
                attack_accuracy=atk_ref.get("accuracy"),
                attack_macro_f1=atk_ref.get("macro_f1"),
                attack_asr=atk_ref.get("asr"),
                detection_config=det_cfg,
                detection_metrics=det_metrics,
                train_loss=[float(x) for x in (train_m.get("train_loss") or [])],
                train_acc=[float(x) for x in (train_m.get("train_acc") or [])],
                total_time_sec=_clean_float(train_m.get("total_time")),
                checkpoint_path=ckpt_candidate if has_ckpt else None,
                confusion_matrix_path=cm_candidate if has_cm else None,
                recovery_analysis_path=ra_candidate if has_ra else None,
                detection_errors_path=err_candidate if has_err else None,
            )
        )

    runs.sort(key=lambda r: (r.ac_suite, r.rate, r.seed))
    return runs


def build_recovery_comparison_df(recovery_runs: list[ACRecoveryRun]) -> pd.DataFrame:
    """Xây dựng bảng tổng hợp đối chiếu Baseline vs Backdoor Attack vs AC Recovery."""
    rows: list[dict[str, Any]] = []
    for r in recovery_runs:
        det_p = _clean_float(r.detection_metrics.get("precision"))
        det_r = _clean_float(r.detection_metrics.get("recall"))
        det_f1 = _clean_float(r.detection_metrics.get("f1"))
        det_fn = _clean_int(r.detection_metrics.get("fn"))
        det_tp = _clean_int(r.detection_metrics.get("tp"))
        det_fp = _clean_int(r.detection_metrics.get("fp"))

        rows.append(
            {
                "ac_suite": r.ac_suite,
                "attack_experiment": r.attack_experiment,
                "rate": r.rate,
                "rate_pct": r.rate_pct,
                "seed": r.seed,
                "epochs": r.epochs,
                "train_before": r.train_before,
                "train_after": r.train_after,
                "flagged_count": r.flagged_count,
                "retained_ratio_pct": r.retained_ratio * 100.0,
                "detector_tp": det_tp,
                "detector_fp": det_fp,
                "detector_fn": det_fn,
                "detector_precision_pct": det_p * 100.0 if det_p is not None else np.nan,
                "detector_recall_pct": det_r * 100.0 if det_r is not None else np.nan,
                "detector_f1_pct": det_f1 * 100.0 if det_f1 is not None else np.nan,
                "baseline_acc_pct": r.baseline_accuracy * 100.0 if r.baseline_accuracy is not None else np.nan,
                "attack_acc_pct": r.attack_accuracy * 100.0 if r.attack_accuracy is not None else np.nan,
                "recovery_acc_pct": r.clean_accuracy * 100.0,
                "delta_acc_vs_attack_pp": (
                    (r.clean_accuracy - r.attack_accuracy) * 100.0
                    if r.attack_accuracy is not None
                    else np.nan
                ),
                "delta_acc_vs_baseline_pp": (
                    (r.clean_accuracy - r.baseline_accuracy) * 100.0
                    if r.baseline_accuracy is not None
                    else np.nan
                ),
                "baseline_f1_pct": r.baseline_macro_f1 * 100.0 if r.baseline_macro_f1 is not None else np.nan,
                "attack_f1_pct": r.attack_macro_f1 * 100.0 if r.attack_macro_f1 is not None else np.nan,
                "recovery_f1_pct": r.clean_macro_f1 * 100.0,
                "attack_asr_pct": r.attack_asr * 100.0 if r.attack_asr is not None else np.nan,
                "recovery_asr_pct": r.backdoor_asr * 100.0,
                "delta_asr_vs_attack_pp": (
                    (r.backdoor_asr - r.attack_asr) * 100.0
                    if r.attack_asr is not None
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 4. Phân tích chi tiết cụm 38 lớp (`clusters.json`) & PCA 2D (`sample_results.csv`)
# --------------------------------------------------------------------------- #
def load_run_clusters_df(
    clusters_path: Path,
    class_names: dict[int, str] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Đọc `clusters.json` (tự động tải từ R2 nếu thiếu) và chuẩn hóa thành bảng 38 lớp."""
    raw = _read_json_cloud_ready(clusters_path)
    classes_dict = raw.get("classes") or {}
    if not classes_dict:
        return raw, pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for k_str, info in classes_dict.items():
        c_idx = int(k_str)
        rel_sizes = info.get("relative_size") or [np.nan, np.nan]
        r0 = float(rel_sizes[0]) if len(rel_sizes) > 0 else np.nan
        r1 = float(rel_sizes[1]) if len(rel_sizes) > 1 else np.nan
        smaller = min(r0, r1) if (not math.isnan(r0) and not math.isnan(r1)) else np.nan
        larger = max(r0, r1) if (not math.isnan(r0) and not math.isnan(r1)) else np.nan
        cname = (class_names or {}).get(c_idx, f"Class {c_idx}")
        crit = bool(info.get("criterion_met", False))
        rows.append(
            {
                "class_idx": c_idx,
                "class_name": cname,
                "is_backdoor_target": c_idx == BACKDOOR_TARGET_CLASS_IDX,
                "sample_count": int(info.get("sample_count", 0)),
                "status": str(info.get("status", "unknown")),
                "cluster_0_pct": r0 * 100.0 if not math.isnan(r0) else np.nan,
                "cluster_1_pct": r1 * 100.0 if not math.isnan(r1) else np.nan,
                "smaller_cluster_ratio": smaller,
                "smaller_cluster_pct": smaller * 100.0 if not math.isnan(smaller) else np.nan,
                "larger_cluster_pct": larger * 100.0 if not math.isnan(larger) else np.nan,
                "silhouette": _clean_float(info.get("silhouette")),
                "criterion_met": crit,
                "flagged_cluster": info.get("flagged_cluster"),
                "flagged_count": int(info.get("flagged_count", 0)),
                "decision_label": (
                    "🚩 Gắn cờ cụm nhỏ (Suspected Poison)"
                    if crit
                    else "✅ Giữ nguyên cả 2 cụm (Không thỏa ngưỡng)"
                ),
            }
        )
    df = pd.DataFrame(rows).sort_values("class_idx", kind="stable").reset_index(drop=True)
    return raw, df


def load_run_sample_pca(
    sample_results_path: Path,
    class_names: dict[int, str] | None = None,
) -> pd.DataFrame:
    """Tải theo yêu cầu (on-demand từ R2) và chuẩn hóa `sample_results.csv` để vẽ PCA 2D."""
    df = _read_csv_cloud_ready(sample_results_path)
    if df.empty:
        return df

    df = df.copy()
    df["assigned_label"] = pd.to_numeric(df["assigned_label"], errors="coerce").fillna(-1).astype(int)
    df["is_poison"] = df["is_poison"].astype(str).str.lower().isin({"true", "1", "yes"})
    df["flagged"] = df["flagged"].astype(str).str.lower().isin({"true", "1", "yes"})
    df["pca_1"] = pd.to_numeric(df["pca_1"], errors="coerce")
    df["pca_2"] = pd.to_numeric(df["pca_2"], errors="coerce")
    df["true_source_class"] = df["sample_id"].map(parse_class_from_sample_id)
    if class_names:
        df["assigned_class_name"] = df["assigned_label"].map(
            lambda idx: class_names.get(int(idx), f"Class {idx}")
        )
    else:
        df["assigned_class_name"] = df["assigned_label"].map(lambda idx: f"Class {idx}")

    conditions = [
        df["is_poison"] & df["flagged"],
        (~df["is_poison"]) & df["flagged"],
        df["is_poison"] & (~df["flagged"]),
        (~df["is_poison"]) & (~df["flagged"]),
    ]
    choices = [
        "TP — Mẫu độc bắt đúng (Flagged Poison)",
        "FP — Mẫu sạch gắn cờ nhầm (Flagged Clean)",
        "FN — Mẫu độc lọt lưới (Missed Poison)",
        "TN — Mẫu sạch giữ lại (Kept Clean)",
    ]
    df["outcome"] = np.select(conditions, choices, default="Unknown")
    return df


def load_recovery_analysis(recovery_analysis_path: Path) -> dict[str, Any]:
    """Đọc `recovery_analysis.json` của E-AC3 / E-AC4 (tự tải từ R2 nếu thiếu)."""
    return _read_json_cloud_ready(recovery_analysis_path)
