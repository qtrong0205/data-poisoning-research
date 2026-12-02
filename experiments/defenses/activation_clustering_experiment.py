"""Run Activation Clustering against one trained backdoor checkpoint.

By default manifests are discovered below
``$DP_DRIVE_ROOT/data/poisoned/backdoor``.
The manifest records poison status and assigned labels; BackdoorDataset
recreates the trigger online from the original images in ``data/splits``.
"""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loading.data_setup import (
    BackdoorDataset,
    ImageDataset,
    LabelFlippingDataset,
    create_dataloader,
    create_transform,
)
from src.defenses.activation_clustering.clustering import activation_clustering
from src.defenses.activation_clustering.feature_extractor import extract_activations
from src.evaluation.defenses.activation_clustering.detection_metric import detection_metrics
from src.models.baseline.model_builder import build_model


BACKDOOR_CONFIG = PROJECT_ROOT / "configs/attacks/backdoor/backdoor.yaml"
DATASET_CONFIG = PROJECT_ROOT / "configs/dataset/dataset.yaml"
BASELINE_CONFIG = PROJECT_ROOT / "configs/baseline/baseline.yaml"
DEFENSE_CONFIG = PROJECT_ROOT / "configs/defense/activation_clustering/activation_clustering.yaml"


def read_yaml(path):
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def rate_name(rate):
    return f"{float(rate):.2f}"


def resolve_drive_data():
    if os.environ.get("DP_DATA_ROOT"):
        return Path(os.environ["DP_DATA_ROOT"])
    if os.environ.get("DP_DRIVE_ROOT"):
        return Path(os.environ["DP_DRIVE_ROOT"]) / "data"
    return PROJECT_ROOT / "data"


def find_manifest(explicit, drive_data, experiment_id, rate):
    if explicit:
        candidates = [Path(explicit).expanduser()]
    else:
        attack_data = Path(os.environ.get(
            "DP_BACKDOOR_DATA_ROOT", drive_data / "poisoned" / "backdoor"
        ))
        rate_dir = f"rate_{rate_name(rate)}"
        candidates = [
            attack_data / experiment_id / rate_dir / "poison_manifest.json",
            attack_data / experiment_id / rate_dir / "manifest_train.csv",
            attack_data / rate_dir / "poison_manifest.json",
            attack_data / rate_dir / "manifest_train.csv",
            attack_data / experiment_id / "poison_manifest.json",
            attack_data / experiment_id / "manifest_train.csv",
            attack_data / "poison_manifest.json",
            attack_data / "manifest_train.csv",
            drive_data / "poisoned/backdoor" / experiment_id / rate_dir / "poison_manifest.json",
            drive_data / "poisoned" / "backdoor" / experiment_id / rate_dir / "manifest_train.csv",
            PROJECT_ROOT / "data/poisoned/backdoor" / experiment_id / rate_dir / "manifest_train.csv",
        ]
        candidates.extend(sorted(attack_data.glob(f"**/{rate_dir}/poison_manifest.json")))
        candidates.extend(sorted(attack_data.glob(f"**/{rate_dir}/manifest_train.csv")))
    # Prefer poison_manifest.json when available; its sibling CSV supplies the
    # row fields while the JSON's poisoned_samples list is the poison-status source.
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "Poisoned train manifest not found. Expected poison_manifest.json or manifest_train.csv under "
        f"{os.environ.get('DP_BACKDOOR_DATA_ROOT', drive_data / 'poisoned' / 'backdoor')} "
        "(or data/poisoned/backdoor). Pass --manifest with the exact CSV path."
    )


def resolve_checkpoint(explicit, attack_config, experiment_id, rate, size, position, seed):
    if explicit:
        path = Path(explicit).expanduser()
        return path if path.is_absolute() else PROJECT_ROOT / path

    experiment = attack_config["experiments"][experiment_id]
    output_dir = Path(experiment["output_dir"])
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    relative = (
        Path(f"rate_{rate_name(rate)}")
        / f"size_{size}"
        / position
        / f"seed_{seed}"
        / "final_model.pth"
    )
    # Current Attack configs write below output_dir/checkpoints. Shared Drive
    # notebooks also expose experiments/backdoor/checkpoints as a symlink, so
    # accept the equivalent experiment-scoped layouts there.
    shared_checkpoints = Path(os.environ.get(
        "DP_CHECKPOINTS_ROOT", PROJECT_ROOT / "experiments" / "backdoor" / "checkpoints"
    )) / "backdoor"
    if not shared_checkpoints.is_dir():
        shared_checkpoints = PROJECT_ROOT / "experiments" / "backdoor" / "checkpoints"

    candidates = [
        output_dir / "checkpoints" / relative,
        shared_checkpoints / experiment_id / relative,
        shared_checkpoints / experiment_id / "checkpoints" / relative,
        shared_checkpoints / output_dir.name / relative,
        shared_checkpoints / output_dir.name / "checkpoints" / relative,
        shared_checkpoints / relative,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    # Return the configured canonical location so callers can give a useful
    # missing-checkpoint message when none of the supported layouts exists.
    return candidates[0]


def save_json(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)


def plot_pca(coords, labels, is_poison, target_label, out_path):
    chosen = np.flatnonzero(np.asarray(labels) == target_label)
    if not len(chosen):
        return
    points = coords[chosen]
    valid = np.isfinite(points).all(axis=1)
    chosen, points = chosen[valid], points[valid]
    if not len(chosen):
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 6))
    for poisoned, color, name in ((False, "#3977b8", "clean"), (True, "#d94b45", "poisoned")):
        mask = np.asarray(is_poison, dtype=bool)[chosen] == poisoned
        if mask.any():
            plt.scatter(points[mask, 0], points[mask, 1], s=18, alpha=0.7,
                        c=color, label=name, edgecolors="none")
    plt.title(f"PCA projection, assigned label {target_label}")
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def run(args):
    started = time.perf_counter()
    attack_type = args.attack_type
    dataset_config = read_yaml(DATASET_CONFIG)["dataset"]
    baseline_config = read_yaml(BASELINE_CONFIG)
    defense = read_yaml(DEFENSE_CONFIG)["defense"]
    if args.layer is not None:
        defense["layer"] = args.layer
    if args.n_components is not None:
        defense["n_components"] = args.n_components
    if args.size_threshold is not None:
        defense["size_threshold"] = args.size_threshold
    if args.silhouette_threshold is not None:
        defense["silhouette_threshold"] = args.silhouette_threshold
    drive_data = resolve_drive_data()

    if attack_type == "backdoor":
        attack = read_yaml(BACKDOOR_CONFIG)
        if args.experiment not in attack["experiments"]:
            raise ValueError(f"Unknown Backdoor experiment {args.experiment!r}")
        experiment = attack["experiments"][args.experiment]
        rate = args.rate if args.rate is not None else float(experiment["poisoning_rates"][0])
        size = args.trigger_size
        if size is None:
            size = experiment.get("trigger_size_px", attack["attack"]["trigger"]["default_size_px"])
            if size == "default":
                size = attack["attack"]["trigger"]["default_size_px"]
        position = args.trigger_position or experiment.get("trigger_position", attack["attack"]["trigger"]["default_position"])
        if position == "default":
            position = attack["attack"]["trigger"]["default_position"]
        seed = args.seed if args.seed is not None else experiment.get("seed", experiment.get("seeds", [42])[0])
        manifest_path = find_manifest(args.manifest, drive_data, args.experiment, rate)
        checkpoint_path = resolve_checkpoint(args.checkpoint, attack, args.experiment, rate, size, position, seed)
        attack_data_config = attack["data"]
        attack_settings = attack["attack"]
    else:
        lf_config_path = PROJECT_ROOT / "configs/attacks/Label_flipping/Label_flipping.yaml"
        attack = read_yaml(lf_config_path)
        if args.experiment not in attack["experiments"]:
            raise ValueError(f"Unknown Label Flipping experiment {args.experiment!r}")
        experiment = dict(attack.get("attack", {}))
        experiment.update(attack["experiments"][args.experiment])
        rates = experiment.get("poisoning_rates", [])
        if not rates:
            raise ValueError(f"{args.experiment} has no poisoning rates configured")
        rate = args.rate if args.rate is not None else float(rates[0])
        seed = args.seed if args.seed is not None else experiment.get("seed", experiment.get("seeds", [42])[0])
        size = None
        position = None
        attack_data_config = attack["data"]
        manifest_root = Path(attack_data_config["poisoned_manifest_root"])
        if not manifest_root.is_absolute():
            manifest_root = PROJECT_ROOT / manifest_root
        manifest_path = Path(args.manifest).expanduser() if args.manifest else (
            manifest_root / args.experiment / f"rate_{rate:.2f}" / "manifest_train.csv"
        )
        checkpoint_path = Path(args.checkpoint).expanduser() if args.checkpoint else (
            PROJECT_ROOT / "experiments/label_flipping/checkpoints" / args.experiment
            / f"rate_{rate:.2f}" / f"seed_{seed}" / "final_model.pth"
        )
        attack_settings = attack.get("attack", {})

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Attack checkpoint not found: {checkpoint_path}. Pass --checkpoint or train this variant first.")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Poisoned manifest not found: {manifest_path}. Pass --manifest with the manifest for this exact attack run.")

    if manifest_path.suffix.lower() == ".json":
        frame = None
        with manifest_path.open(encoding="utf-8") as stream:
            payload = json.load(stream)
        if isinstance(payload, dict):
            records = payload.get("samples", payload.get("data", payload.get("records")))
            if isinstance(records, list):
                payload = records
            elif isinstance(payload.get("poisoned_samples"), list):
                # JSON is the requested poison manifest: it provides the
                # authoritative poisoned IDs. The sibling CSV provides each
                # sample's path, assigned label, and class name.
                sibling_csv = manifest_path.with_name("manifest_train.csv")
                if not sibling_csv.is_file():
                    raise ValueError(
                        f"{manifest_path} contains poisoned sample IDs but no row records; "
                        f"missing sibling manifest_train.csv: {sibling_csv}"
                    )
                frame = pd.read_csv(sibling_csv)
                if "sample_id" not in frame.columns:
                    raise ValueError(f"{sibling_csv} is missing sample_id")
                poisoned_ids = {str(sample_id) for sample_id in payload["poisoned_samples"]}
                available_ids = set(frame["sample_id"].astype(str))
                unknown_ids = poisoned_ids - available_ids
                if unknown_ids:
                    raise ValueError(
                        f"{manifest_path} lists {len(unknown_ids)} poisoned IDs absent from {sibling_csv}"
                    )
                if payload.get("total_samples") is not None and int(payload["total_samples"]) != len(frame):
                    raise ValueError(
                        f"{manifest_path} total_samples={payload['total_samples']} but "
                        f"{sibling_csv} has {len(frame)} rows"
                    )
                if payload.get("poison_count") is not None and int(payload["poison_count"]) != len(poisoned_ids):
                    raise ValueError(
                        f"{manifest_path} poison_count does not match poisoned_samples"
                    )
                frame["is_poisoned"] = frame["sample_id"].astype(str).isin(poisoned_ids)
            else:
                payload = records
        if frame is None:
            if not isinstance(payload, list) or not all(isinstance(row, dict) for row in payload):
                raise ValueError(
                    "JSON manifest must contain row records; metadata-only poison_manifest.json "
                    "requires a sibling manifest_train.csv"
                )
            frame = pd.DataFrame(payload)
    else:
        frame = pd.read_csv(manifest_path)
    required = {"sample_id", "rel_path", "label", "class_name", "is_poisoned"}
    aliases = {"is_poison": "is_poisoned", "assigned_label": "label", "image_path": "rel_path"}
    frame = frame.rename(columns={key: value for key, value in aliases.items() if key in frame.columns and value not in frame.columns})
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Poisoned manifest {manifest_path} missing columns: {sorted(missing)}")
    if frame.sample_id.duplicated().any():
        raise ValueError(f"Duplicate sample_id values in {manifest_path}")

    mapping_path = drive_data / "splits/class_to_idx.json"
    if not mapping_path.is_file():
        mapping_path = PROJECT_ROOT / attack_data_config["class_mapping"]
    if not mapping_path.is_file():
        raise FileNotFoundError(f"Class mapping not found: {mapping_path}")
    split_root = drive_data / "splits"
    if not split_root.is_dir():
        split_root = PROJECT_ROOT / "data/splits"
    if args.dataset_root:
        image_root = Path(args.dataset_root).expanduser()
    elif attack_type == "label_flipping":
        image_root = split_root
    else:
        backdoor_root = Path(os.environ.get(
            "DP_BACKDOOR_DATA_ROOT", drive_data / "poisoned" / "backdoor"
        ))
        sample_paths = [str(rel_path) for rel_path in frame["rel_path"].head(25)]
        backdoor_hits = sum((backdoor_root / rel_path).is_file() for rel_path in sample_paths)
        split_hits = sum((split_root / rel_path).is_file() for rel_path in sample_paths)
        image_root = backdoor_root if backdoor_hits > split_hits else split_root

    if attack_type == "backdoor":
        target_label = int(attack_settings["target"]["label"])
        trigger = dict(attack_settings["trigger"])
        trigger.update({"size_px": int(size), "position": position})
        dataset_class = BackdoorDataset
        dataset_kwargs = {"trigger_config": trigger}
    else:
        target_name = experiment.get("target_class", attack.get("attack", {}).get("target_class"))
        target_label = None
        if target_name in json.loads(mapping_path.read_text(encoding="utf-8")):
            target_label = int(json.loads(mapping_path.read_text(encoding="utf-8"))[target_name])
        if target_label is None:
            poison_col = "is_poisoned" if "is_poisoned" in frame else "is_poison"
            poisoned_frame = frame[frame[poison_col].astype(str).str.lower().isin({"1", "true", "yes"})]
            if len(poisoned_frame):
                target_label = int(poisoned_frame["label"].mode().iloc[0])
            else:
                target_label = int(frame["label"].mode().iloc[0])
        dataset_class = LabelFlippingDataset
        dataset_kwargs = {}
        trigger = None
    if manifest_path.suffix.lower() == ".json":
        # BackdoorDataset currently consumes CSV; materialize the normalized JSON
        # records temporarily. It loads rows eagerly, so the temporary file can
        # be removed immediately after construction.
        with tempfile.TemporaryDirectory(prefix="activation-clustering-") as temp_dir:
            csv_manifest = Path(temp_dir) / "manifest_train.csv"
            frame.to_csv(csv_manifest, index=False)
            dataset = dataset_class(
                manifest_path=str(csv_manifest), dataset_root=str(image_root),
                class_mapping_path=str(mapping_path),
                transform=create_transform(tuple(dataset_config["image_size"]), train=False),
                **dataset_kwargs,
            )
    else:
        dataset = dataset_class(
            manifest_path=str(manifest_path), dataset_root=str(image_root),
            class_mapping_path=str(mapping_path),
            transform=create_transform(tuple(dataset_config["image_size"]), train=False),
            **dataset_kwargs,
        )
    loader = create_dataloader(
        dataset, batch_size=int(baseline_config["training"]["batch_size"]),
        num_workers=int(baseline_config["training"].get("num_workers", 0)),
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(
        num_classes=int(dataset_config["num_classes"]), device=device, pretrained=False
    )
    state = torch.load(checkpoint_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)

    features, labels, sample_ids = extract_activations(
        model, loader, device, layer=defense.get("layer", "pooled_features")
    )
    flagged, cluster_info, coords = activation_clustering(
        features, labels,
        n_components=int(defense.get("n_components", 10)),
        k=int(defense.get("n_clusters", 2)),
        size_thr=float(defense.get("size_threshold", 0.35)),
        sil_thr=float(defense.get("silhouette_threshold", 0.15)),
        min_size=int(defense.get("min_class_size", 20)),
        seed=int(seed),
    )
    frame_poison = frame.set_index("sample_id").loc[sample_ids, "is_poisoned"]
    is_poison = frame_poison.astype(str).str.strip().str.lower().isin({"1", "true", "yes"}).to_numpy()
    if not np.array_equal(labels.astype(int), frame.set_index("sample_id").loc[sample_ids, "label"].astype(int).to_numpy()):
        raise ValueError("Dataset label order does not match manifest sample IDs")
    metrics = detection_metrics(flagged, is_poison)
    metrics["detect_time_sec"] = float(time.perf_counter() - started)

    default_run_id = (
        f"{args.experiment}_rate_{rate_name(rate)}_size_{size}_{position}_seed_{seed}"
        if attack_type == "backdoor" else
        f"LF_{args.experiment}_rate_{rate_name(rate)}_seed_{seed}"
    )
    if any(value is not None for value in (
        args.layer, args.n_components, args.size_threshold, args.silhouette_threshold
    )):
        default_run_id += (
            f"_ac_{defense['layer']}_pca{defense['n_components']}"
            f"_size{defense['size_threshold']}_sil{defense['silhouette_threshold']}"
        )
    run_id = args.run_id or default_run_id
    results_root = Path(os.environ.get("DP_RESULTS_ROOT", PROJECT_ROOT / "experiments/defenses/results"))
    out_dir = results_root / "activation_clustering" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json({"flagged_ids": [sid for sid, flag in zip(sample_ids, flagged) if flag]}, out_dir / "flagged_ids.json")
    save_json(metrics, out_dir / "metrics.json")
    save_json({"attack_type": attack_type, "experiment": args.experiment, "rate": rate, "seed": seed, "trigger_size": size, "trigger_position": position, "classes": cluster_info, "layer": defense.get("layer"), "defense_config": defense, "manifest": str(manifest_path), "dataset_root": str(image_root), "checkpoint": str(checkpoint_path)}, out_dir / "clusters.json")
    result_rows = pd.DataFrame({
        "sample_id": sample_ids, "assigned_label": labels.astype(int),
        "is_poison": is_poison, "flagged": flagged,
        "pca_1": coords[:, 0], "pca_2": coords[:, 1],
    })
    result_rows.to_csv(out_dir / "sample_results.csv", index=False)
    plot_pca(coords, labels, is_poison, target_label, out_dir / "pca_target_class.png")
    print(json.dumps({"output_dir": str(out_dir), "sample_count": len(sample_ids), "metrics": metrics}, indent=2))
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attack-type", choices=["backdoor", "label_flipping"], default="backdoor")
    parser.add_argument("--experiment", default="E-BD1", help="Backdoor experiment ID, e.g. E-BD1")
    parser.add_argument("--rate", type=float, help="Poisoning rate; defaults to the first configured rate")
    parser.add_argument("--trigger-size", type=int)
    parser.add_argument("--trigger-position", choices=["bottom_right", "top_left", "center"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--manifest", help="Explicit poisoned manifest CSV/JSON; otherwise searches Drive data/poisoned/backdoor")
    parser.add_argument("--dataset-root", help="Image root; defaults to data/poisoned/backdoor when manifest paths exist there, otherwise data/splits")
    parser.add_argument("--checkpoint", help="Explicit attack checkpoint path")
    parser.add_argument("--run-id", help="Output subfolder name")
    parser.add_argument("--layer", choices=["pooled_features", "logits"], help="Override layer for E-AC2")
    parser.add_argument("--n-components", type=int, help="Override PCA dimensions for E-AC2")
    parser.add_argument("--size-threshold", type=float, help="Override cluster size threshold for E-AC2")
    parser.add_argument("--silhouette-threshold", type=float, help="Override silhouette threshold for E-AC2")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
