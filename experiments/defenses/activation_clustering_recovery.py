"""Retrain and evaluate a Backdoor model after Activation Clustering filtering."""

import argparse
import copy
import json
import os
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.backdoor.experiment import (
    build_dataloaders,
    get_experiment_variants,
    set_seed,
)
from src.evaluation.attacks.backdoor.eval import evaluate_model
from src.models.baseline.engine import train
from src.models.baseline.model_builder import build_model


BACKDOOR_CONFIG = PROJECT_ROOT / "configs/attacks/backdoor/backdoor.yaml"
DATASET_CONFIG = PROJECT_ROOT / "configs/dataset/dataset.yaml"
BASELINE_CONFIG = PROJECT_ROOT / "configs/baseline/baseline.yaml"


def read_yaml(path):
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def rate_name(rate):
    return f"{float(rate):.2f}"


def default_run_id(experiment_id, variant):
    return (
        f"{experiment_id}_rate_{rate_name(variant['poisoning_rate'])}"
        f"_size_{variant['trigger_size_px']}_{variant['trigger_position']}"
        f"_seed_{variant['seed']}"
    )


def save_json(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, default=str)


def bool_series(series):
    return series.astype(str).str.strip().str.lower().isin({"1", "true", "yes"})


def load_detection_manifest(path):
    path = Path(path)
    if path.suffix.lower() != ".json":
        frame = pd.read_csv(path)
    else:
        frame = None
        with path.open(encoding="utf-8") as stream:
            payload = json.load(stream)
        if isinstance(payload, dict):
            records = payload.get("samples", payload.get("data", payload.get("records")))
            if isinstance(records, list):
                payload = records
            elif isinstance(payload.get("poisoned_samples"), list):
                # The JSON is the poison-ID manifest; use its sibling CSV for
                # sample paths/labels, and derive the poison flag from the JSON.
                sibling_csv = path.with_name("manifest_train.csv")
                if not sibling_csv.is_file():
                    raise ValueError(
                        f"{path} lists poisoned IDs but has no sibling manifest_train.csv: {sibling_csv}"
                    )
                frame = pd.read_csv(sibling_csv)
                if "sample_id" not in frame.columns:
                    raise ValueError(f"{sibling_csv} is missing sample_id")
                poisoned_ids = {str(sample_id) for sample_id in payload["poisoned_samples"]}
                unknown_ids = poisoned_ids - set(frame["sample_id"].astype(str))
                if unknown_ids:
                    raise ValueError(
                        f"{path} lists {len(unknown_ids)} poisoned IDs absent from {sibling_csv}"
                    )
                if payload.get("total_samples") is not None and int(payload["total_samples"]) != len(frame):
                    raise ValueError(
                        f"{path} total_samples={payload['total_samples']} but {sibling_csv} has {len(frame)} rows"
                    )
                if payload.get("poison_count") is not None and int(payload["poison_count"]) != len(poisoned_ids):
                    raise ValueError(f"{path} poison_count does not match poisoned_samples")
                frame["is_poisoned"] = frame["sample_id"].astype(str).isin(poisoned_ids)
            else:
                payload = records
        if frame is None:
            if not isinstance(payload, list) or not all(isinstance(row, dict) for row in payload):
                raise ValueError(
                    "JSON manifest must contain row records or poisoned_samples with sibling manifest_train.csv"
                )
            frame = pd.DataFrame(payload)
    aliases = {
        "is_poison": "is_poisoned",
        "assigned_label": "label",
        "image_path": "rel_path",
    }
    return frame.rename(columns={key: value for key, value in aliases.items()
                                 if key in frame.columns and value not in frame.columns})


def pick_variant(args, experiment, attack_config):
    variants = get_experiment_variants(experiment, attack_config["attack"]["trigger"])
    rate = args.rate if args.rate is not None else float(experiment["poisoning_rates"][0])
    trigger_cfg = attack_config["attack"]["trigger"]
    size = args.trigger_size
    if size is None:
        size = experiment.get("trigger_size_px", trigger_cfg["default_size_px"])
        if size == "default":
            size = trigger_cfg["default_size_px"]
    position = args.trigger_position or experiment.get(
        "trigger_position", trigger_cfg["default_position"]
    )
    if position == "default":
        position = trigger_cfg["default_position"]
    seed = args.seed if args.seed is not None else experiment.get(
        "seed", experiment.get("seeds", [42])[0]
    )
    matches = [
        variant for variant in variants
        if abs(variant["poisoning_rate"] - float(rate)) < 1e-9
        and variant["trigger_size_px"] == int(size)
        and variant["trigger_position"] == position
        and variant["seed"] == int(seed)
    ]
    if len(matches) != 1:
        raise ValueError(
            "Requested rate/trigger/seed does not match one configured Attack variant."
        )
    return matches[0]


def run(args):
    attack_config = read_yaml(BACKDOOR_CONFIG)
    dataset_config = read_yaml(DATASET_CONFIG)
    baseline_config = read_yaml(BASELINE_CONFIG)
    defense_config = read_yaml(
        PROJECT_ROOT / "configs/defense/activation_clustering/activation_clustering.yaml"
    )
    experiment_id = args.experiment
    if experiment_id not in attack_config["experiments"]:
        raise ValueError(f"Unknown Backdoor experiment: {experiment_id}")
    experiment = dict(attack_config["experiments"][experiment_id])
    experiment["id"] = experiment_id
    variant = pick_variant(args, experiment, attack_config)
    detection_id = args.detection_run_id or default_run_id(experiment_id, variant)

    results_root = Path(os.environ.get(
        "DP_RESULTS_ROOT", PROJECT_ROOT / "experiments/defenses/results"
    ))
    recovery_id = args.recovery_run_id or f"{detection_id}_recovery"
    out_dir = results_root / "activation_clustering" / "recovery" / recovery_id
    detection_dir = Path(args.detection_dir).expanduser() if args.detection_dir else (
        results_root / "activation_clustering" / detection_id
    )
    flagged_path = detection_dir / "flagged_ids.json"
    sample_results_path = detection_dir / "sample_results.csv"
    clusters_path = detection_dir / "clusters.json"
    for required in (flagged_path, sample_results_path, clusters_path):
        if not required.is_file():
            raise FileNotFoundError(f"Missing Detection artifact: {required}")

    with flagged_path.open(encoding="utf-8") as stream:
        flagged_payload = json.load(stream)
    flagged_ids = flagged_payload.get("flagged_ids") if isinstance(flagged_payload, dict) else flagged_payload
    if not isinstance(flagged_ids, list):
        raise ValueError("flagged_ids.json must contain a list or {flagged_ids: [...]} object")
    exclude_ids = {str(sample_id) for sample_id in flagged_ids}
    sample_results = pd.read_csv(sample_results_path)
    required_columns = {"sample_id", "assigned_label", "is_poison", "flagged"}
    if required_columns - set(sample_results.columns):
        raise ValueError(f"sample_results.csv must include {sorted(required_columns)}")
    sample_results["sample_id"] = sample_results["sample_id"].astype(str)
    sample_results["is_poison"] = bool_series(sample_results["is_poison"])
    sample_results["flagged"] = bool_series(sample_results["flagged"])
    result_flagged_ids = set(sample_results.loc[sample_results.flagged, "sample_id"])
    if result_flagged_ids != exclude_ids:
        raise ValueError("flagged_ids.json does not match sample_results.csv")

    with clusters_path.open(encoding="utf-8") as stream:
        cluster_payload = json.load(stream)
    manifest_value = cluster_payload.get("manifest")
    if not manifest_value:
        raise ValueError("clusters.json must record the manifest path used for Detection")
    manifest_path = Path(manifest_value)
    frame = load_detection_manifest(manifest_path)
    if "sample_id" not in frame:
        raise ValueError("Poison manifest must have sample_id")
    if "is_poisoned" not in frame:
        raise ValueError("Poison manifest must have is_poisoned (or is_poison)")
    if set(sample_results.sample_id) != set(frame.sample_id.astype(str)):
        raise ValueError("Detection sample IDs do not match the selected poison manifest")

    mapping_path = PROJECT_ROOT / dataset_config["dataset"]["split_dir"] / "class_to_idx.json"
    if not mapping_path.is_file():
        drive_data = Path(os.environ.get("DP_DATA_ROOT", ""))
        mapping_path = drive_data / "splits/class_to_idx.json"
    with mapping_path.open(encoding="utf-8") as stream:
        class_to_idx = json.load(stream)
    idx_to_class = {int(index): name for name, index in class_to_idx.items()}
    sample_results["class_name"] = sample_results["assigned_label"].map(idx_to_class)
    sample_results["error_type"] = ""
    sample_results.loc[sample_results.flagged & ~sample_results.is_poison, "error_type"] = "false_positive_clean_removed"
    sample_results.loc[~sample_results.flagged & sample_results.is_poison, "error_type"] = "false_negative_poison_missed"
    errors = sample_results[sample_results.error_type != ""].copy()
    false_positive_by_class = (
        errors[errors.error_type == "false_positive_clean_removed"]
        .groupby("class_name").size().sort_values(ascending=False).to_dict()
    )
    false_negative_by_class = (
        errors[errors.error_type == "false_negative_poison_missed"]
        .groupby("class_name").size().sort_values(ascending=False).to_dict()
    )
    nonseparated_clusters = []
    ac_cfg = cluster_payload.get("defense_config", defense_config["defense"])
    for label, details in cluster_payload.get("classes", {}).items():
        if details.get("status") != "clustered" or not details.get("criterion_met", False):
            reasons = []
            if details.get("status") != "clustered":
                reasons.append(details.get("reason", "class_was_skipped"))
            else:
                if details.get("silhouette", -1) <= ac_cfg.get("silhouette_threshold", 0.15):
                    reasons.append("silhouette_below_threshold")
                sizes = details.get("relative_size", [])
                if sizes and min(sizes) >= ac_cfg.get("size_threshold", 0.35):
                    reasons.append("small_cluster_size_threshold_not_met")
            nonseparated_clusters.append({
                "label": int(label),
                "class_name": idx_to_class.get(int(label), str(label)),
                "status": details.get("status"),
                "reasons": reasons,
                "relative_size": details.get("relative_size"),
                "silhouette": details.get("silhouette"),
                "silhouette_threshold": ac_cfg.get("silhouette_threshold"),
            })

    # Recovery uses the same manifest, trigger, image root, rate, and seed as Detection.
    dataset_root = args.dataset_root or cluster_payload.get("dataset_root")
    temp_context = tempfile.TemporaryDirectory(prefix="ac-recovery-") if manifest_path.suffix.lower() == ".json" else None
    try:
        train_manifest = manifest_path
        if temp_context is not None:
            csv_path = Path(temp_context.name) / "manifest_train.csv"
            frame.to_csv(csv_path, index=False)
            train_manifest = csv_path
        set_seed(variant["seed"])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        loaders = build_dataloaders(
            backdoor_config=attack_config,
            dataset_config=dataset_config,
            baseline_config=baseline_config,
            experiment=experiment,
            variant=variant,
            device=device,
            exclude_ids=exclude_ids,
            train_manifest_override=train_manifest,
            dataset_root_override=dataset_root,
            asr_manifest_output=out_dir / "asr_test_manifest.csv",
        )
    finally:
        if temp_context is not None:
            temp_context.cleanup()
    (train_loader, clean_loader, asr_loader, class_names, target_label,
     trigger_config, used_manifest, asr_manifest) = loaders
    remaining_ids = {str(sample["sample_id"]) for sample in train_loader.dataset.samples}
    if remaining_ids & exclude_ids:
        raise RuntimeError("Some flagged sample IDs remained in the recovery train set")

    # Create a fresh model; do not load the attacked checkpoint.
    model = build_model(
        num_classes=int(dataset_config["dataset"]["num_classes"]),
        device=device,
        pretrained=bool(baseline_config["model"].get("pretrained", True)),
    )
    training_cfg = attack_config.get("training", {})
    learning_rate = float(training_cfg.get("learning_rate", baseline_config["training"]["learning_rate"]))
    optimizer_name = training_cfg.get("optimizer", baseline_config["training"].get("optimizer", "Adam"))
    if optimizer_name.lower() != "adam":
        raise ValueError(f"Unsupported recovery optimizer: {optimizer_name}")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_name = training_cfg.get("loss", "CrossEntropyLoss")
    if loss_name != "CrossEntropyLoss":
        raise ValueError(f"Unsupported recovery loss: {loss_name}")

    checkpoint_out = out_dir / "checkpoint" / "recovered_model.pth"
    out_dir.mkdir(parents=True, exist_ok=True)
    history = train(
        model=model,
        train_dataloader=train_loader,
        loss_fn=torch.nn.CrossEntropyLoss(),
        optimizer=optimizer,
        epochs=int(experiment["epochs"]),
        device=device,
        checkpoint_path=str(checkpoint_out),
    )

    evaluation = evaluate_model(
        model=model,
        clean_dataloader=clean_loader,
        asr_dataloader=asr_loader,
        device=device,
        target_label=target_label,
        class_names=class_names,
        clean_predictions_path=out_dir / "clean_predictions.csv",
        asr_predictions_path=out_dir / "asr_predictions.csv",
        return_details=True,
    )
    confusion = evaluation["clean"]["confusion_matrix"]
    confusion.savefig(out_dir / "clean_confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(confusion)

    metrics = {
        "run_metadata": {
            "recovery_run_id": recovery_id,
            "detection_run_id": detection_id,
            "attack_experiment": experiment_id,
            "variant": variant,
            "epochs": int(experiment["epochs"]),
            "seed": variant["seed"],
            "flagged_count": len(exclude_ids),
            "train_count_before_filter": len(sample_results),
            "train_count_after_filter": len(train_loader.dataset),
            "retained_ratio": len(train_loader.dataset) / len(sample_results),
            "train_manifest": str(manifest_path),
            "attack_checkpoint_reference": cluster_payload.get("checkpoint"),
            "recovery_checkpoint": str(checkpoint_out),
        },
        "clean": {
            "accuracy": evaluation["clean"]["metrics"]["accuracy"],
            "macro_f1": evaluation["clean"]["metrics"]["f1_score"],
        },
        "backdoor": {"asr": evaluation["backdoor"]["metrics"]["asr"]},
        "training": history,
        "artifacts": {
            "clean_confusion_matrix": str(out_dir / "clean_confusion_matrix.png"),
            "clean_predictions": str(out_dir / "clean_predictions.csv"),
            "asr_predictions": str(out_dir / "asr_predictions.csv"),
            "asr_test_manifest": str(asr_manifest),
        },
    }
    save_json(metrics, out_dir / "metrics.json")
    save_json({
        "false_positive_count": int((sample_results.flagged & ~sample_results.is_poison).sum()),
        "false_negative_count": int((~sample_results.flagged & sample_results.is_poison).sum()),
        "false_positive_by_class": false_positive_by_class,
        "false_negative_by_class": false_negative_by_class,
        "clusters_not_clearly_separated": nonseparated_clusters,
    }, out_dir / "recovery_analysis.json")
    errors.to_csv(out_dir / "detection_errors.csv", index=False)
    sample_results.to_csv(out_dir / "detection_samples_with_class.csv", index=False)
    with (out_dir / "training_history.json").open("w", encoding="utf-8") as stream:
        json.dump(history, stream, indent=2)
    with (out_dir / "config_snapshot.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump({
            "attack_experiment": experiment_id,
            "variant": variant,
            "attack_training": training_cfg,
            "baseline_model": baseline_config["model"],
            "defense_config": defense_config,
            "detection_defense_config": cluster_payload.get("defense_config", defense_config["defense"]),
            "excluded_ids_file": str(flagged_path),
        }, stream, sort_keys=False, allow_unicode=True)

    print(json.dumps({"output_dir": str(out_dir), "metrics": metrics}, indent=2, default=str))
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["eac3", "eac4"], default="eac3")
    parser.add_argument("--experiment", default="E-BD4")
    parser.add_argument("--rate", type=float)
    parser.add_argument("--rates", nargs="+", type=float, help="Rates for a recovery sweep or E-AC4 confirm")
    parser.add_argument("--trigger-size", type=int)
    parser.add_argument("--trigger-position", choices=["bottom_right", "top_left", "center"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--seeds", nargs="+", type=int, help="Seeds for a confirm run")
    parser.add_argument("--detection-run-id")
    parser.add_argument("--detection-dir", help="Directory containing flagged_ids.json and Detection artifacts")
    parser.add_argument("--dataset-root", help="Image root override; useful for older Detection outputs without dataset_root metadata")
    parser.add_argument("--recovery-run-id")
    return parser.parse_args()


def main():
    args = parse_args()
    attack_config = read_yaml(BACKDOOR_CONFIG)
    if args.experiment not in attack_config["experiments"]:
        raise ValueError(f"Unknown Backdoor experiment: {args.experiment}")
    experiment = attack_config["experiments"][args.experiment]
    configured_seeds = experiment.get("seeds", [experiment.get("seed", 42)])
    rates = args.rates or ([args.rate] if args.rate is not None else [])
    if args.stage == "eac4":
        if experiment.get("dataset_scope") != "full":
            raise ValueError("E-AC4 requires an Attack experiment configured with dataset_scope: full")
        if len(rates) != 2:
            raise ValueError("E-AC4 requires exactly two --rates")
        seeds = args.seeds or [int(seed) for seed in configured_seeds]
        if len(seeds) != 3:
            raise ValueError("E-AC4 requires exactly three --seeds")
    else:
        if not rates:
            rates = [float(experiment["poisoning_rates"][0])]
        seeds = args.seeds or ([args.seed] if args.seed is not None else [int(configured_seeds[0])])

    if len(rates) * len(seeds) > 1 and (
        args.detection_dir or args.detection_run_id or args.recovery_run_id
    ):
        raise ValueError("For multi-run recovery, omit custom single-run directory/IDs so each Attack run maps automatically")

    summary = []
    for rate in rates:
        for seed in seeds:
            one = copy.copy(args)
            one.rate = float(rate)
            one.seed = int(seed)
            one.rates = None
            one.seeds = None
            metrics = run(one)
            summary.append({
                "experiment": args.experiment,
                "rate": float(rate),
                "seed": int(seed),
                "accuracy": metrics["clean"]["accuracy"],
                "macro_f1": metrics["clean"]["macro_f1"],
                "asr": metrics["backdoor"]["asr"],
                "retained_ratio": metrics["run_metadata"]["retained_ratio"],
                "recovery_run_id": metrics["run_metadata"]["recovery_run_id"],
            })
    if len(summary) > 1 or args.stage == "eac4":
        results_root = Path(os.environ.get(
            "DP_RESULTS_ROOT", PROJECT_ROOT / "experiments/defenses/results"
        )) / "activation_clustering" / "recovery"
        results_root.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(summary).to_csv(
            results_root / f"{args.stage}_summary.csv", index=False
        )
        print(f"Recovery summary: {results_root / f'{args.stage}_summary.csv'}")
        if args.stage == "eac4":
            aggregate = pd.DataFrame(summary).groupby("rate").agg({
                "accuracy": ["mean", "std"],
                "macro_f1": ["mean", "std"],
                "asr": ["mean", "std"],
                "retained_ratio": ["mean", "std"],
            })
            aggregate.columns = [f"{metric}_{stat}" for metric, stat in aggregate.columns]
            aggregate.reset_index().to_csv(results_root / "eac4_aggregate.csv", index=False)
            print(f"Confirm aggregate: {results_root / 'eac4_aggregate.csv'}")


if __name__ == "__main__":
    main()
