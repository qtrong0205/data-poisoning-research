"""Sinh dữ liệu GIẢ (synthetic) để xem thử giao diện analysis khi chưa có kết quả thật.

    python -m demo.dev.make_sample_results sample_results
    DEMO_EXTRA_RESULTS_ROOTS=sample_results python -m streamlit run demo/app.py

Các file nằm trong sample_results/backdoor/ và sample_results/label_flipping/.
Số liệu chỉ để kiểm tra giao diện, KHÔNG phải kết quả thí nghiệm.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RATES = [0, 1, 2, 5, 10, 20, 30, 40]
CLASSES = [f"Class_{i:02d}" for i in range(38)]


def _asr(rate, size, pos_bonus, rng):
    midpoint = {8: 9.0, 16: 4.0, 32: 2.0}[size] - pos_bonus
    value = 100 / (1 + np.exp(-(rate - midpoint) / 1.8))
    return float(np.clip(value + rng.normal(0, 1.2), 0, 100))


def make(out: Path) -> None:
    rng = np.random.default_rng(0)
    bd = out / "backdoor"
    lf = out / "label_flipping"
    bd.mkdir(parents=True, exist_ok=True)
    lf.mkdir(parents=True, exist_ok=True)

    # E-BD1: quét rate, per-run, thang 0–1
    rows = []
    for seed in (42, 43, 44):
        for rate in RATES:
            rows.append({
                "experiment": "E-BD1", "poisoning_rate": rate / 100, "seed": seed,
                "trigger_size": 16, "trigger_position": "bottom_right", "target_class": "Class_00",
                "asr": _asr(rate, 16, 0, rng) / 100,
                "clean_accuracy": (95.6 - 0.04 * rate + rng.normal(0, 0.25)) / 100,
                "macro_f1": (95.0 - 0.05 * rate + rng.normal(0, 0.3)) / 100,
            })
    pd.DataFrame(rows).to_csv(bd / "backdoor_E-BD1_rate_runs_SYNTHETIC.csv", index=False)

    # E-BD2/E-BD3: trigger size & position ở rate cố định, đã tổng hợp mean/std, thang 0–100
    rows = []
    for exp, sizes, positions in (("E-BD2", (8, 16, 32), ("bottom_right",)),
                                  ("E-BD3", (16,), ("bottom_right", "top_left", "center"))):
        for rate in (5, 10):
            for size in sizes:
                for pos in positions:
                    bonus = {"bottom_right": 0, "top_left": 1.0, "center": -1.5}[pos]
                    vals = [_asr(rate, size, bonus, rng) for _ in range(3)]
                    acc = [95.6 - 0.04 * rate + rng.normal(0, 0.25) for _ in range(3)]
                    rows.append({
                        "experiment": exp, "rate": rate, "trigger_size": size, "trigger_position": pos,
                        "n_seeds": 3, "asr_mean": np.mean(vals), "asr_std": np.std(vals, ddof=1),
                        "clean_accuracy_mean": np.mean(acc), "clean_accuracy_std": np.std(acc, ddof=1),
                    })
    pd.DataFrame(rows).to_csv(bd / "backdoor_E-BD2_E-BD3_trigger_aggregated_SYNTHETIC.csv", index=False)

    # Per-class (rate 10, 1 seed)
    rows = [{"experiment": "E-BD1", "poisoning_rate": 10, "seed": 42, "class_name": c,
             "precision": float(np.clip(rng.normal(0.95, 0.04), 0, 1)),
             "recall": float(np.clip(rng.normal(0.94, 0.05), 0, 1)),
             "f1": float(np.clip(rng.normal(0.945, 0.04), 0, 1)),
             "asr": 0.0 if c == "Class_00" else float(np.clip(rng.normal(0.9, 0.1), 0, 1))}
            for c in CLASSES]
    pd.DataFrame(rows).to_csv(bd / "backdoor_E-BD1_per_class_SYNTHETIC.csv", index=False)

    # Label flipping (để kiểm tra trang LF dùng biểu đồ mới)
    rows = []
    for strategy in ("random", "targeted"):
        for seed in (42, 43, 44):
            for rate in RATES:
                drop = rate * (0.45 if strategy == "random" else 0.8)
                rows.append({"experiment": "E-LF1", "strategy": strategy, "rate": rate / 100, "seed": seed,
                             "accuracy": (95.6 - drop + rng.normal(0, 0.4)) / 100,
                             "macro_f1": (95.0 - drop * 1.1 + rng.normal(0, 0.5)) / 100})
    pd.DataFrame(rows).to_csv(lf / "label_flipping_E-LF1_runs_SYNTHETIC.csv", index=False)
    rows = [{"experiment": "E-LF1", "rate": 0.2, "class_name": c,
             "f1_score_poisoned": float(np.clip(rng.normal(0.8, 0.12), 0, 1)),
             "f1_drop": float(np.clip(rng.normal(0.14, 0.1), 0, 1))} for c in CLASSES]
    pd.DataFrame(rows).to_csv(lf / "label_flipping_E-LF1_per_class_SYNTHETIC.csv", index=False)


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "sample_results")
    make(target)
    print(f"Đã tạo dữ liệu mẫu tại {target.resolve()}")
