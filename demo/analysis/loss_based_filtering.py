"""Logic nạp dữ liệu, chuẩn hóa nhãn và phân tích cho pipeline phòng thủ Loss-based Filtering.

Lưu ý quan trọng về quy ước đặt tên E-LF*:
- Trong `results/label_flipping/E-LF*`, `E-LF1 / E-LF2 / E-LF3` là mã các kịch bản
  TẤN CÔNG LẬT NHÃN (Label Flipping Attack).
- Trong `results/defenses/loss-based_filtering/E-LF*` (và cột `exp` của `summary_all.csv`),
  cùng ký hiệu `E-LF1 / E-LF2 / E-LF3` được dùng lại để chỉ việc ÁP DỤNG PIPELINE PHÒNG THỦ
  Loss-based / kNN Filtering lên tập dữ liệu và checkpoint bị nhiễm độc của kịch bản tấn công
  `E-LF*` tương ứng — KHÔNG phải viết tắt của "Experiment — Loss-based Filtering".

Module này cung cấp bộ nhãn hiển thị chuẩn hóa (disambiguated badges) để giao diện demo
luôn tách biệt rõ kết quả Tấn công (Label Flipping) và Phòng thủ (Loss-based Filtering).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from demo.config import (
    LOSS_BASED_FILTERING_DIR,
    PROJECT_ROOT,
    RESULTS_DATA_ROOT,
    RESULTS_R2_PREFIX,
    RESULTS_ROOTS,
)
from demo.core.cloud_storage import is_r2_configured, list_r2_object_keys


# --------------------------------------------------------------------------- #
# Từ điển kịch bản & nhãn phân biệt E-LF* (Attack vs Defense)
# --------------------------------------------------------------------------- #
ELF_SCENARIO_INFO: dict[str, dict[str, str]] = {
    "E-LF1": {
        "code": "E-LF1",
        "attack_name": "Random Label Flipping — Rate Sweep",
        "attack_short": "Random LF (Sweep 30%)",
        "scope_note": "Subset 30% (13,028 mẫu train) · 3 epochs · Random all-classes",
        "attack_badge": "[ATTACK · Label Flipping] E-LF1 — Random Sweep (30%)",
        "defense_badge": "[DEFENSE · Loss-based Filtering] LBF phòng thủ trên Attack E-LF1",
        "defense_short": "🛡️ LBF ← Attack E-LF1 (Random 30%)",
        "chart_series": "LBF Defense @ Attack E-LF1 (Random 30%)",
    },
    "E-LF2": {
        "code": "E-LF2",
        "attack_name": "Targeted Label Flipping (Northern Leaf Blight → Cercospora Leaf Spot)",
        "attack_short": "Targeted LF (Source→Target 30%)",
        "scope_note": "Subset 30% · Chỉ lật mẫu lớp nguồn (Northern Leaf Blight → Cercospora) · 3 epochs",
        "attack_badge": "[ATTACK · Label Flipping] E-LF2 — Targeted Source→Target (30%)",
        "defense_badge": "[DEFENSE · Loss-based Filtering] LBF phòng thủ trên Attack E-LF2",
        "defense_short": "🛡️ LBF ← Attack E-LF2 (Targeted)",
        "chart_series": "LBF Defense @ Attack E-LF2 (Targeted)",
    },
    "E-LF3": {
        "code": "E-LF3",
        "attack_name": "Confirmatory Random Label Flipping",
        "attack_short": "Confirmatory Random LF (5 ep)",
        "scope_note": "Kịch bản xác nhận (Confirmatory Random) · 5 epochs · Rates 5%, 10%, 20%",
        "attack_badge": "[ATTACK · Label Flipping] E-LF3 — Confirmatory Random",
        "defense_badge": "[DEFENSE · Loss-based Filtering] LBF phòng thủ trên Attack E-LF3",
        "defense_short": "🛡️ LBF ← Attack E-LF3 (Confirm Random)",
        "chart_series": "LBF Defense @ Attack E-LF3 (Confirm Random)",
    },
}

_ELF_PATTERN = re.compile(r"(E-LF\d+)", re.IGNORECASE)
_RATE_PATTERN = re.compile(r"rate_(\d+(?:\.\d+)?)", re.IGNORECASE)
_SEED_PATTERN = re.compile(r"seed_(\d+)", re.IGNORECASE)


def extract_elf_code(text: str) -> str | None:
    match = _ELF_PATTERN.search(str(text))
    return match.group(1).upper() if match else None


def get_elf_scenario_info(exp_code: str) -> dict[str, str]:
    key = str(exp_code).strip().upper()
    if key in ELF_SCENARIO_INFO:
        return ELF_SCENARIO_INFO[key]
    return {
        "code": key,
        "attack_name": f"Label Flipping Scenario ({key})",
        "attack_short": f"Label Flipping ({key})",
        "scope_note": "Kịch bản tấn công lật nhãn",
        "attack_badge": f"[ATTACK · Label Flipping] {key}",
        "defense_badge": f"[DEFENSE · Loss-based Filtering] LBF phòng thủ trên Attack {key}",
        "defense_short": f"🛡️ LBF ← Attack {key}",
        "chart_series": f"LBF Defense @ Attack {key}",
    }


def format_defense_exp_label(exp_code: str, mode: str = "short") -> str:
    """Trả về nhãn hiển thị đã khử nhập nhằng cho mã E-LF* trong pipeline phòng thủ.

    mode: "short" | "full" | "chart"
    """
    info = get_elf_scenario_info(exp_code)
    if mode == "full":
        return info["defense_badge"]
    if mode == "chart":
        return info["chart_series"]
    return info["defense_short"]


def is_defense_path(path: Path) -> bool:
    parts_norm = [p.lower().replace("-", "_") for p in Path(path).parts]
    return any(
        token in part
        for part in parts_norm
        for token in ("defenses", "defense", "loss_based_filtering", "activation_clustering")
    )


def is_loss_based_filtering_path(path: Path) -> bool:
    normalized = str(path).lower().replace("-", "_")
    return "loss_based_filtering" in normalized or "loss_filtering" in normalized


def classify_pipeline_tag(path: Path) -> dict[str, Any]:
    """Phân loại đường dẫn file kết quả để gắn nhãn rõ ràng trên UI (tránh nhầm E-LF*)."""
    path = Path(path)
    normalized = str(path).lower().replace("-", "_")
    elf_code = extract_elf_code(str(path))

    if is_loss_based_filtering_path(path):
        target_note = f" (phòng thủ trên Attack {elf_code})" if elf_code else ""
        return {
            "pipeline": "defense_lbf",
            "badge": f"🛡️ [DEFENSE · Loss-based Filtering{target_note}]",
            "is_elf_ambiguous": True,
            "elf_code": elf_code,
        }
    if "activation_clustering" in normalized:
        eac_m = re.search(r"(E-AC\d+)", str(path), re.IGNORECASE)
        eac_tag = f" {eac_m.group(1).upper()}" if eac_m else ""
        return {
            "pipeline": "defense_ac",
            "badge": f"🛡️ [DEFENSE · Activation Clustering{eac_tag}]",
            "is_elf_ambiguous": False,
            "elf_code": elf_code,
        }
    if is_defense_path(path):
        return {
            "pipeline": "defense_other",
            "badge": "🛡️ [DEFENSE]",
            "is_elf_ambiguous": bool(elf_code),
            "elf_code": elf_code,
        }
    if "label_flipping" in normalized or "labelflipping" in normalized or elf_code:
        return {
            "pipeline": "attack_lf",
            "badge": f"⚔️ [ATTACK · Label Flipping{f' {elf_code}' if elf_code else ''}]",
            "is_elf_ambiguous": True,
            "elf_code": elf_code,
        }
    if "backdoor" in normalized or "e_bd" in normalized:
        return {
            "pipeline": "attack_bd",
            "badge": "⚔️ [ATTACK · Backdoor]",
            "is_elf_ambiguous": False,
            "elf_code": None,
        }
    if "baseline" in normalized:
        return {
            "pipeline": "baseline",
            "badge": "🌿 [BASELINE]",
            "is_elf_ambiguous": False,
            "elf_code": None,
        }
    return {
        "pipeline": "other",
        "badge": "📄 [RESULT]",
        "is_elf_ambiguous": bool(elf_code),
        "elf_code": elf_code,
    }


# --------------------------------------------------------------------------- #
# ROC-AUC / PR-AUC & đường cong không phụ thuộc scikit-learn
# --------------------------------------------------------------------------- #
def binary_roc_curve_and_auc(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    mask = np.isfinite(s)
    y, s = y[mask], s[mask]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), float("nan")

    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    distinct_idx = np.where(np.diff(s_sorted))[0]
    threshold_idxs = np.r_[distinct_idx, y_sorted.size - 1]

    tps = np.cumsum(y_sorted)[threshold_idxs]
    fps = (1 + threshold_idxs) - tps

    tps = np.r_[0, tps]
    fps = np.r_[0, fps]

    fpr = fps / n_neg
    tpr = tps / n_pos
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    return fpr, tpr, auc


def binary_pr_curve_and_ap(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    mask = np.isfinite(s)
    y, s = y[mask], s[mask]
    n_pos = int((y == 1).sum())
    if n_pos == 0 or y.size == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 0.0]), float("nan")

    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    distinct_idx = np.where(np.diff(s_sorted))[0]
    threshold_idxs = np.r_[distinct_idx, y_sorted.size - 1]

    tps = np.cumsum(y_sorted)[threshold_idxs].astype(np.float64)
    fps = ((1 + threshold_idxs) - tps).astype(np.float64)

    precision = tps / np.maximum(tps + fps, 1.0)
    recall = tps / n_pos

    rec_full = np.r_[0.0, recall]
    prec_full = np.r_[1.0, precision]
    ap = float(np.sum((rec_full[1:] - rec_full[:-1]) * precision))
    return rec_full, prec_full, ap


def downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 250) -> tuple[np.ndarray, np.ndarray]:
    if len(x) <= max_points:
        return x, y
    idx = np.unique(np.linspace(0, len(x) - 1, max_points).round().astype(int))
    return x[idx], y[idx]


# --------------------------------------------------------------------------- #
# Cấu trúc dữ liệu từng lần chạy Loss-based Filtering
# --------------------------------------------------------------------------- #
@dataclass
class LBFRunRecord:
    exp: str
    rate: float
    seed: int
    run_dir: Path
    detection: dict[str, Any] = field(default_factory=dict)
    recovery: dict[str, Any] = field(default_factory=dict)
    baseline: dict[str, Any] = field(default_factory=dict)
    attack: dict[str, Any] = field(default_factory=dict)
    oracle: dict[str, Any] = field(default_factory=dict)
    controls: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    raw_row: dict[str, Any] = field(default_factory=dict)
    has_summary_csv_control_swap: bool = False
    defense_results_path: Path | None = None
    detection_metrics_path: Path | None = None
    detection_scores_path: Path | None = None
    flagged_ids_path: Path | None = None
    recovery_history_path: Path | None = None
    recovery_summary_path: Path | None = None
    controls_path: Path | None = None
    checkpoint_path: Path | None = None

    @property
    def rate_pct(self) -> float:
        return round(self.rate * 100.0, 2)

    @property
    def run_id(self) -> str:
        return f"{self.exp} / rate_{self.rate:.2f} / seed_{self.seed}"

    @property
    def disambiguated_title(self) -> str:
        info = get_elf_scenario_info(self.exp)
        return (
            f"{info['defense_short']} · Rate {self.rate_pct:g}% · Seed {self.seed} "
            f"[mã gốc: {self.exp}]"
        )


def _clean_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def find_lbf_roots() -> list[Path]:
    """Tìm các thư mục chứa kết quả `loss-based_filtering` (ưu tiên cấu hình gốc + extra roots)."""
    candidates: list[Path] = []
    if Path(LOSS_BASED_FILTERING_DIR).exists():
        candidates.append(Path(LOSS_BASED_FILTERING_DIR).resolve())

    dir_names = ("loss-based_filtering", "loss_based_filtering", "loss_filtering")
    for root in RESULTS_ROOTS:
        root_p = Path(root)
        if not root_p.exists():
            continue
        if root_p.name.lower() in dir_names:
            candidates.append(root_p.resolve())
        for name in dir_names:
            sub = root_p / name
            if sub.exists():
                candidates.append(sub.resolve())
            sub_def = root_p / "defenses" / name
            if sub_def.exists():
                candidates.append(sub_def.resolve())

    seen = set()
    unique: list[Path] = []
    for p in candidates:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return unique


def _parse_run_coords_from_path(run_dir: Path) -> tuple[str, float, int] | None:
    text = "/".join(run_dir.parts[-4:])
    exp = extract_elf_code(text)
    rate_m = _RATE_PATTERN.search(text)
    seed_m = _SEED_PATTERN.search(text)
    if not (exp and rate_m and seed_m):
        return None
    return exp, float(rate_m.group(1)), int(seed_m.group(1))


def _parse_recovery_summary_csv(csv_path: Path) -> dict[str, dict[str, float | None]]:
    """Đọc `recovery_summary.csv` (có trong E-LF1/rate_0.10/seed_42) để lấy đúng Baseline & Attack gốc."""
    df = pd.read_csv(csv_path)
    label_col = df.columns[0]
    parsed: dict[str, dict[str, float | None]] = {}
    for _, row in df.iterrows():
        name = str(row[label_col]).strip()
        metrics = {
            "accuracy": _clean_float(row.get("accuracy")),
            "precision": _clean_float(row.get("precision")),
            "recall": _clean_float(row.get("recall")),
            "f1_score": _clean_float(row.get("f1_score")),
        }
        lower = name.lower()
        if lower.startswith("baseline"):
            parsed["baseline"] = metrics
        elif lower.startswith("attack"):
            parsed["attack"] = metrics
        elif lower.startswith("defense"):
            parsed["recovery"] = metrics
        elif "kc-a" in lower:
            parsed["KC_A_poison_retrain"] = metrics
        elif "kc-b" in lower:
            parsed["KC_B_clean_retrain"] = metrics
        elif "kc-c" in lower or "oracle" in lower:
            parsed["oracle"] = metrics
    return parsed


def discover_lbf_runs(lbf_root: Path | None = None) -> list[LBFRunRecord]:
    roots = [Path(lbf_root).resolve()] if lbf_root is not None else find_lbf_roots()
    runs: list[LBFRunRecord] = []

    for root in roots:
        if not root.exists():
            continue
        summary_csv_path = root / "summary_all.csv"
        summary_lookup: dict[tuple[str, float, int], dict[str, Any]] = {}
        if summary_csv_path.exists():
            try:
                sdf = pd.read_csv(summary_csv_path)
                for _, srow in sdf.iterrows():
                    key = (
                        str(srow.get("exp", "")).strip().upper(),
                        round(float(srow.get("rate", 0.0)), 4),
                        int(srow.get("seed", 42)),
                    )
                    summary_lookup[key] = srow.to_dict()
            except Exception:
                pass

        r2_ckpt_keys: set[str] = set()
        if is_r2_configured():
            try:
                rel_ckpt_dir = (root / "demo_checkpoint").resolve().relative_to(
                    Path(RESULTS_DATA_ROOT).resolve()
                )
                r2_ckpt_prefix = (
                    RESULTS_R2_PREFIX.rstrip("/")
                    + "/"
                    + rel_ckpt_dir.as_posix().rstrip("/")
                    + "/"
                )
                r2_ckpt_keys = list_r2_object_keys(r2_ckpt_prefix)
            except ValueError:
                r2_ckpt_keys = set()

        marker_dirs: set[Path] = set()
        for fname in ("defense_results.json", "detection_metrics.json"):
            for fpath in root.rglob(fname):
                if "demo_checkpoint" not in fpath.parts:
                    marker_dirs.add(fpath.parent)

        for run_dir in sorted(marker_dirs, key=lambda p: str(p).lower()):
            coords = _parse_run_coords_from_path(run_dir)
            if coords is None:
                continue
            exp, rate, seed = coords

            def_res_path = run_dir / "defense_results.json"
            det_met_path = run_dir / "detection_metrics.json"
            det_scr_path = run_dir / "detection_scores.csv"
            flg_ids_path = run_dir / "flagged_ids.json"
            rec_his_path = run_dir / "recovery_history.csv"
            rec_sum_path = run_dir / "recovery_summary.csv"
            ctrl_path = run_dir / "controls.json"

            ckpt_candidate = (
                root
                / "demo_checkpoint"
                / exp
                / f"rate_{rate:.2f}"
                / f"seed_{seed}"
                / "recovered_model.pth"
            )
            if not ckpt_candidate.exists():
                ckpt_r2_key = None
                try:
                    rel_ckpt = ckpt_candidate.resolve().relative_to(
                        Path(RESULTS_DATA_ROOT).resolve()
                    )
                    ckpt_r2_key = (
                        RESULTS_R2_PREFIX.rstrip("/")
                        + "/"
                        + rel_ckpt.as_posix()
                    )
                except ValueError:
                    ckpt_r2_key = None
                if not (ckpt_r2_key and ckpt_r2_key in r2_ckpt_keys):
                    ckpt_candidate = None

            def_data: dict[str, Any] = {}
            if def_res_path.exists():
                with def_res_path.open("r", encoding="utf-8") as f:
                    def_data = json.load(f)

            det_data: dict[str, Any] = dict(def_data.get("detection") or {})
            if det_met_path.exists():
                with det_met_path.open("r", encoding="utf-8") as f:
                    det_file_data = json.load(f)
                det_data = {**det_file_data, **det_data}

            rec_data: dict[str, Any] = dict(def_data.get("recovery") or {})
            base_data: dict[str, Any] = dict(def_data.get("baseline") or {})
            atk_data: dict[str, Any] = dict(def_data.get("attack") or {})
            ctrl_data: dict[str, Any] = dict(def_data.get("controls") or {})
            if ctrl_path.exists() and not ctrl_data:
                with ctrl_path.open("r", encoding="utf-8") as f:
                    ctrl_data = json.load(f)

            oracle_data: dict[str, Any] = {}
            if isinstance(ctrl_data.get("oracle"), dict):
                oracle_data = dict(ctrl_data["oracle"])
            elif isinstance(ctrl_data.get("C"), dict):
                oracle_data = dict(ctrl_data["C"])

            raw_row: dict[str, Any] = dict(def_data.get("row") or {})
            summary_row = summary_lookup.get((exp, round(rate, 4), seed), {})
            if not raw_row and summary_row:
                raw_row = dict(summary_row)

            has_swap = False
            if rec_sum_path.exists():
                parsed_sum = _parse_recovery_summary_csv(rec_sum_path)
                if not base_data and "baseline" in parsed_sum:
                    base_data = parsed_sum["baseline"]
                if not atk_data and "attack" in parsed_sum:
                    atk_data = parsed_sum["attack"]
                if not rec_data and "recovery" in parsed_sum:
                    rec_data = parsed_sum["recovery"]
                if not oracle_data and "oracle" in parsed_sum:
                    oracle_data = parsed_sum["oracle"]

                # Kiểm tra trường hợp summary_all.csv gán nhầm KC-A (nhãn bị lật) vào baseline_acc
                # và KC-B (nhãn gốc) vào attack_acc ở E-LF1.
                csv_base = _clean_float(summary_row.get("baseline_acc"))
                csv_atk = _clean_float(summary_row.get("attack_acc"))
                true_base = _clean_float(base_data.get("accuracy"))
                true_atk = _clean_float(atk_data.get("accuracy"))
                if (
                    csv_base is not None
                    and csv_atk is not None
                    and true_base is not None
                    and true_atk is not None
                    and abs(csv_base - true_atk) < 0.005
                    and abs(csv_atk - true_base) < 0.005
                ):
                    has_swap = True

            extra_data: dict[str, Any] = dict(def_data.get("extra") or {})
            for extra_key in ("defense_source_recall", "defense_src_to_tgt_rate", "attack_adoption_rate"):
                val = _clean_float(raw_row.get(extra_key))
                if val is None:
                    val = _clean_float(summary_row.get(extra_key))
                if val is not None:
                    extra_data[extra_key] = val

            runs.append(
                LBFRunRecord(
                    exp=exp,
                    rate=rate,
                    seed=seed,
                    run_dir=run_dir,
                    detection=det_data,
                    recovery=rec_data,
                    baseline=base_data,
                    attack=atk_data,
                    oracle=oracle_data,
                    controls=ctrl_data,
                    extra=extra_data,
                    raw_row={**summary_row, **raw_row},
                    has_summary_csv_control_swap=has_swap,
                    defense_results_path=def_res_path if def_res_path.exists() else None,
                    detection_metrics_path=det_met_path if det_met_path.exists() else None,
                    detection_scores_path=det_scr_path if det_scr_path.exists() else None,
                    flagged_ids_path=flg_ids_path if flg_ids_path.exists() else None,
                    recovery_history_path=rec_his_path if rec_his_path.exists() else None,
                    recovery_summary_path=rec_sum_path if rec_sum_path.exists() else None,
                    controls_path=ctrl_path if ctrl_path.exists() else None,
                    checkpoint_path=ckpt_candidate,
                )
            )

    runs.sort(key=lambda r: (r.exp, r.rate, r.seed))
    return runs


def build_summary_dataframe(
    runs: list[LBFRunRecord],
    *,
    use_verified_recovery_summary: bool = True,
) -> pd.DataFrame:
    """Tổng hợp bảng kết quả chuẩn hóa từ danh sách run, kèm cột nhãn phân biệt E-LF*."""
    rows: list[dict[str, Any]] = []
    for run in runs:
        info = get_elf_scenario_info(run.exp)
        det = run.detection

        if use_verified_recovery_summary and run.baseline and run.attack:
            base_acc = _clean_float(run.baseline.get("accuracy"))
            atk_acc = _clean_float(run.attack.get("accuracy"))
            base_f1 = _clean_float(run.baseline.get("f1_score"))
            atk_f1 = _clean_float(run.attack.get("f1_score"))
        else:
            base_acc = _clean_float(run.raw_row.get("baseline_acc")) or _clean_float(run.baseline.get("accuracy"))
            atk_acc = _clean_float(run.raw_row.get("attack_acc")) or _clean_float(run.attack.get("accuracy"))
            base_f1 = _clean_float(run.raw_row.get("baseline_f1")) or _clean_float(run.baseline.get("f1_score"))
            atk_f1 = _clean_float(run.raw_row.get("attack_f1")) or _clean_float(run.attack.get("f1_score"))

        def_acc = _clean_float(run.recovery.get("accuracy")) or _clean_float(run.raw_row.get("defense_acc"))
        def_f1 = _clean_float(run.recovery.get("f1_score")) or _clean_float(run.raw_row.get("defense_f1"))
        ora_acc = _clean_float(run.oracle.get("accuracy")) or _clean_float(run.raw_row.get("oracle_acc"))
        ora_f1 = _clean_float(run.oracle.get("f1_score"))

        acc_gain_vs_attack = (def_acc - atk_acc) if (def_acc is not None and atk_acc is not None) else None
        acc_gap_vs_baseline = (def_acc - base_acc) if (def_acc is not None and base_acc is not None) else None

        if use_verified_recovery_summary and base_acc is not None and atk_acc is not None and def_acc is not None:
            denom = base_acc - atk_acc
            rec_ratio = (def_acc - atk_acc) / denom if abs(denom) > 1e-9 else None
        else:
            rec_ratio = _clean_float(run.raw_row.get("recovery_ratio"))

        n_train = det.get("n_train")
        n_poison = det.get("n_poison", run.raw_row.get("n_poison"))
        n_flagged = det.get("n_flagged", run.raw_row.get("n_flagged"))
        tp = det.get("tp")
        fp = det.get("fp")
        fn = det.get("fn")
        tn = det.get("tn")

        remaining_ratio = _clean_float(det.get("poison_remaining_ratio"))
        if remaining_ratio is None and fn is not None and n_train is not None and n_flagged is not None:
            kept = max(int(n_train) - int(n_flagged), 1)
            remaining_ratio = float(fn) / kept

        rows.append(
            {
                "defense_pipeline": "🛡️ Defense: Loss-based Filtering",
                "exp_raw": run.exp,
                "target_attack_scenario": info["attack_badge"],
                "display_group": info["chart_series"],
                "short_badge": info["defense_short"],
                "rate": run.rate,
                "rate_pct": run.rate_pct,
                "seed": run.seed,
                "detector_method": str(det.get("method", "knn")).upper(),
                "knn_k": det.get("k", 10),
                "threshold": det.get("threshold", 0.5),
                "precision": _clean_float(det.get("precision")),
                "recall": _clean_float(det.get("recall")),
                "detector_f1": _clean_float(det.get("f1")),
                "fpr": _clean_float(det.get("fpr")),
                "retained_data_ratio": _clean_float(det.get("retained_data_ratio")),
                "roc_auc": _clean_float(det.get("roc_auc")),
                "pr_auc": _clean_float(det.get("pr_auc")),
                "roc_auc_loss": _clean_float(det.get("roc_auc_loss")),
                "roc_auc_knn": _clean_float(det.get("roc_auc_knn")) or _clean_float(det.get("roc_auc")),
                "pr_auc_loss": _clean_float(det.get("pr_auc_loss")),
                "pr_auc_knn": _clean_float(det.get("pr_auc_knn")) or _clean_float(det.get("pr_auc")),
                "n_train": int(n_train) if n_train is not None and not pd.isna(n_train) else None,
                "n_poison": int(n_poison) if n_poison is not None and not pd.isna(n_poison) else None,
                "n_flagged": int(n_flagged) if n_flagged is not None and not pd.isna(n_flagged) else None,
                "tp": int(tp) if tp is not None and not pd.isna(tp) else None,
                "fp": int(fp) if fp is not None and not pd.isna(fp) else None,
                "fn": int(fn) if fn is not None and not pd.isna(fn) else None,
                "tn": int(tn) if tn is not None and not pd.isna(tn) else None,
                "poison_remaining_ratio": remaining_ratio,
                "baseline_acc": base_acc,
                "attack_acc": atk_acc,
                "defense_acc": def_acc,
                "oracle_acc": ora_acc,
                "baseline_f1": base_f1,
                "attack_f1": atk_f1,
                "defense_f1": def_f1,
                "oracle_f1": ora_f1,
                "acc_gain_vs_attack": acc_gain_vs_attack,
                "acc_gap_vs_baseline": acc_gap_vs_baseline,
                "recovery_ratio": rec_ratio,
                "defense_source_recall": _clean_float(run.extra.get("defense_source_recall")),
                "defense_src_to_tgt_rate": _clean_float(run.extra.get("defense_src_to_tgt_rate")),
                "attack_adoption_rate": _clean_float(run.extra.get("attack_adoption_rate")),
                "has_checkpoint": run.checkpoint_path is not None,
                "has_summary_csv_swap": run.has_summary_csv_control_swap,
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Phân tích chi tiết `detection_scores.csv` (13,028 mẫu / lượt chạy)
# --------------------------------------------------------------------------- #
def parse_class_from_sample_id(sample_id: str) -> str:
    """Trích xuất tên lớp từ `train:Apple___Apple_scab/xxx.JPG` -> `Apple___Apple_scab`."""
    text = str(sample_id)
    if ":" in text:
        text = text.split(":", 1)[1]
    parts = text.replace("\\", "/").split("/")
    return parts[0] if len(parts) >= 2 else "Unknown"


def load_detection_scores(scores_path: Path) -> pd.DataFrame:
    df = pd.read_csv(scores_path)
    if "is_poison" in df.columns:
        df["is_poison"] = df["is_poison"].astype(str).str.lower().isin({"true", "1", "yes"})
    if "flagged" in df.columns:
        df["flagged"] = df["flagged"].astype(str).str.lower().isin({"true", "1", "yes"})
    for col in ("score", "score_loss", "score_knn"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "sample_id" in df.columns:
        df["class_name"] = df["sample_id"].map(parse_class_from_sample_id)
    return df


def simulate_threshold_metrics(
    scores_df: pd.DataFrame,
    score_col: str,
    cutoff: float,
) -> dict[str, Any]:
    """Mô phỏng kết quả lọc khi gắn cờ các mẫu có `score > cutoff`."""
    valid = scores_df.dropna(subset=[score_col, "is_poison"])
    gt = valid["is_poison"].to_numpy(dtype=bool)
    pred = (valid[score_col].to_numpy(dtype=np.float64) > cutoff)

    n_total = int(len(valid))
    n_poison = int(gt.sum())
    n_clean = n_total - n_poison
    n_flagged = int(pred.sum())
    n_kept = n_total - n_flagged

    tp = int((gt & pred).sum())
    fp = int((~gt & pred).sum())
    fn = int((gt & ~pred).sum())
    tn = int((~gt & ~pred).sum())

    precision = tp / n_flagged if n_flagged > 0 else 0.0
    recall = tp / n_poison if n_poison > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / n_clean if n_clean > 0 else 0.0
    retained_ratio = n_kept / n_total if n_total > 0 else 0.0
    poison_remaining_ratio = fn / n_kept if n_kept > 0 else 0.0

    return {
        "score_col": score_col,
        "cutoff": cutoff,
        "n_total": n_total,
        "n_poison": n_poison,
        "n_clean": n_clean,
        "n_flagged": n_flagged,
        "n_kept": n_kept,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "retained_data_ratio": retained_ratio,
        "poison_remaining_ratio": poison_remaining_ratio,
    }


def compute_per_class_detection(
    scores_df: pd.DataFrame,
    *,
    flagged_mask: pd.Series | None = None,
) -> pd.DataFrame:
    """Thống kê TP, FP, FN, TN, Recall và FPR theo từng lớp PlantVillage (38 lớp)."""
    if "class_name" not in scores_df.columns:
        return pd.DataFrame()
    work = scores_df.copy()
    if flagged_mask is not None:
        work["_flag"] = flagged_mask.astype(bool)
    else:
        work["_flag"] = work["flagged"].astype(bool)

    work["_gt"] = work["is_poison"].astype(bool)
    work["tp"] = (work["_gt"] & work["_flag"]).astype(int)
    work["fp"] = (~work["_gt"] & work["_flag"]).astype(int)
    work["fn"] = (work["_gt"] & ~work["_flag"]).astype(int)
    work["tn"] = (~work["_gt"] & ~work["_flag"]).astype(int)

    grouped = (
        work.groupby("class_name", as_index=False)
        .agg(
            n_total=("_gt", "size"),
            n_poison=("_gt", "sum"),
            n_flagged=("_flag", "sum"),
            tp=("tp", "sum"),
            fp=("fp", "sum"),
            fn=("fn", "sum"),
            tn=("tn", "sum"),
        )
    )
    grouped["n_clean"] = grouped["n_total"] - grouped["n_poison"]
    grouped["class_recall"] = np.where(
        grouped["n_poison"] > 0,
        grouped["tp"] / np.maximum(grouped["n_poison"], 1),
        np.nan,
    )
    grouped["class_fpr"] = np.where(
        grouped["n_clean"] > 0,
        grouped["fp"] / np.maximum(grouped["n_clean"], 1),
        0.0,
    )
    grouped["retained_ratio"] = (grouped["n_total"] - grouped["n_flagged"]) / np.maximum(grouped["n_total"], 1)
    return grouped.sort_values(["n_poison", "n_flagged"], ascending=[False, False], kind="stable").reset_index(drop=True)


def discover_static_summary_figures(lbf_root: Path | None = None) -> list[tuple[str, Path]]:
    roots = [Path(lbf_root).resolve()] if lbf_root is not None else find_lbf_roots()
    found: list[tuple[str, Path]] = []
    for root in roots:
        if not root.exists():
            continue
        for png in sorted(root.glob("summary_*.png")):
            exp = extract_elf_code(png.stem) or png.stem
            found.append((exp, png))
    return found


def relative_to_project(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)
