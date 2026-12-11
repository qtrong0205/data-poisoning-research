"""Compute per-class baseline precision/recall/F1 across confirm seeds."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import classification_report


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_RESULTS_CANDIDATES = (
    PROJECT_ROOT / "results" / "baseline",
    PROJECT_ROOT / "experiments" / "baseline" / "results",
)
SPLIT_DIR = PROJECT_ROOT / "data" / "splits"
OUTPUT_DIR = PROJECT_ROOT / "results" / "baseline" / "analysis"

MODE = "confirm"
SEEDS = [42, 43, 44]


def resolve_results_dir() -> Path:
    for candidate in DEFAULT_RESULTS_CANDIDATES:
        if (candidate / MODE).is_dir():
            return candidate
    return DEFAULT_RESULTS_CANDIDATES[0]


def load_class_mapping() -> dict[int, str]:
    path = SPLIT_DIR / "class_to_idx.json"
    with path.open("r", encoding="utf-8") as file:
        class_to_idx = json.load(file)
    return {int(index): name for name, index in class_to_idx.items()}


def load_predictions(results_dir: Path, seed: int) -> pd.DataFrame:
    path = results_dir / MODE / f"seed_{seed}" / "predictions.csv"
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    required = {"y_true", "y_pred"}
    if not required.issubset(df.columns):
        raise ValueError(
            f"Missing columns in {path}: {required - set(df.columns)}"
        )
    return df


def calculate_per_class(
    df: pd.DataFrame,
    idx_to_class: dict[int, str],
) -> pd.DataFrame:
    class_ids = sorted(idx_to_class.keys())

    report = classification_report(
        df["y_true"],
        df["y_pred"],
        labels=class_ids,
        target_names=[idx_to_class[i] for i in class_ids],
        output_dict=True,
        zero_division=0,
    )

    rows = []
    for class_id in class_ids:
        name = idx_to_class[class_id]
        metrics = report[name]
        rows.append({
            "class_id": class_id,
            "class_name": name,
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1-score"],
            "support": metrics["support"],
        })

    return pd.DataFrame(rows)


def main() -> None:
    results_dir = resolve_results_dir()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    idx_to_class = load_class_mapping()
    all_results = []

    for seed in SEEDS:
        predictions = load_predictions(results_dir, seed)
        per_class = calculate_per_class(predictions, idx_to_class)
        per_class["seed"] = seed
        per_class.to_csv(OUTPUT_DIR / f"per_class_seed_{seed}.csv", index=False)
        all_results.append(per_class)
        print(f"Processed seed {seed}")

    combined = pd.concat(all_results, ignore_index=True)

    summary = (
        combined
        .groupby(["class_id", "class_name"])
        .agg(
            mean_precision=("precision", "mean"),
            std_precision=("precision", "std"),
            mean_recall=("recall", "mean"),
            std_recall=("recall", "std"),
            mean_f1_score=("f1_score", "mean"),
            std_f1_score=("f1_score", "std"),
            mean_support=("support", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(OUTPUT_DIR / "per_class_summary.csv", index=False)

    plot_df = summary.sort_values("mean_f1_score")
    plt.figure(figsize=(13, 15))
    plt.barh(
        plot_df["class_name"],
        plot_df["mean_f1_score"],
        xerr=plot_df["std_f1_score"],
        capsize=2,
    )
    plt.xlabel("Mean F1-score")
    plt.ylabel("Class")
    plt.title("Baseline Per-class F1-score (Mean ± Std)")
    plt.xlim(0, 1.0)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "per_class_f1.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("\n=== PER-CLASS SUMMARY ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
