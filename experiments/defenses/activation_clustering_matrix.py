"""Run E-AC1 detection matrices or E-AC2 parameter comparisons."""

import argparse
import csv
import itertools
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.defenses.activation_clustering_experiment import run as run_detection
from experiments.backdoor.experiment import get_experiment_variants


BACKDOOR_CONFIG = PROJECT_ROOT / "configs/attacks/backdoor/backdoor.yaml"
LABEL_FLIPPING_CONFIG = PROJECT_ROOT / "configs/attacks/label_flipping/label_flipping.yaml"
DEFENSE_CONFIG = PROJECT_ROOT / "configs/defenses/activation_clustering/activation_clustering.yaml"


def read_yaml(path):
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def completed_detection_metrics(spec):
    """Return saved metrics when this exact Detection run already completed."""
    results_root = Path(os.environ.get(
        "DP_RESULTS_ROOT", PROJECT_ROOT / "experiments/defenses/results"
    )) / "activation_clustering"
    if spec["attack_type"] == "backdoor":
        run_id = (
            f"{spec['experiment']}_rate_{float(spec['rate']):.2f}"
            f"_size_{spec['trigger_size']}_{spec['trigger_position']}"
            f"_seed_{spec['seed']}"
        )
    else:
        run_id = f"LF_{spec['experiment']}_rate_{float(spec['rate']):.2f}_seed_{spec['seed']}"
    if spec.get("layer") is not None:
        run_id += (
            f"_ac_{spec['layer']}_pca{spec['n_components']}"
            f"_size{spec['size_threshold']}_sil{spec['silhouette_threshold']}"
        )
    out_dir = results_root / run_id
    required = ("metrics.json", "flagged_ids.json", "clusters.json", "sample_results.csv")
    if not all((out_dir / name).is_file() for name in required):
        return None
    try:
        with (out_dir / "metrics.json").open(encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, json.JSONDecodeError):
        return None


def eac1_runs(attack_types, experiment_filters):
    runs = []
    for attack_type in attack_types:
        config = read_yaml(BACKDOOR_CONFIG if attack_type == "backdoor" else LABEL_FLIPPING_CONFIG)
        configured = config["experiments"]
        selected = experiment_filters or [
            name for name, settings in configured.items()
            if settings.get("mode", "sweep") == "sweep" and settings.get("poisoning_rates")
        ]
        for experiment_name in selected:
            if experiment_name not in configured:
                continue
            settings = configured[experiment_name]
            rates = [float(rate) for rate in settings.get("poisoning_rates", [])]
            if not rates:
                continue
            if attack_type == "backdoor":
                variants = get_experiment_variants(settings, config["attack"]["trigger"])
                for variant in variants:
                    runs.append({
                        "attack_type": attack_type,
                        "experiment": experiment_name,
                        "rate": variant["poisoning_rate"],
                        "seed": variant["seed"],
                        "trigger_size": variant["trigger_size_px"],
                        "trigger_position": variant["trigger_position"],
                    })
            else:
                seeds = settings.get("seeds", [settings.get("seed", 42)])
                for rate, seed in itertools.product(rates, seeds):
                    runs.append({
                        "attack_type": attack_type,
                        "experiment": experiment_name,
                        "rate": rate,
                        "seed": int(seed),
                        "trigger_size": None,
                        "trigger_position": None,
                    })
    return runs


def run_matrix(args):
    rows, missing = [], []
    defense = read_yaml(DEFENSE_CONFIG)
    if args.mode == "eac1":
        run_specs = eac1_runs(args.attack_types, args.experiments)
        for spec in run_specs:
            call_args = SimpleNamespace(
                attack_type=spec["attack_type"], experiment=spec["experiment"],
                rate=spec["rate"], seed=spec["seed"],
                trigger_size=spec["trigger_size"], trigger_position=spec["trigger_position"],
                manifest=None, checkpoint=None, dataset_root=None, run_id=None,
                layer=None, n_components=None, size_threshold=None,
                silhouette_threshold=None,
            )
            cached = completed_detection_metrics(spec)
            if cached is not None:
                print(f"Skipping completed Detection run: {spec}")
                rows.append({**spec, **cached, "status": "already_completed"})
                continue
            try:
                metrics = run_detection(call_args)
                rows.append({**spec, **metrics, "status": "completed"})
            except FileNotFoundError as error:
                missing.append({**spec, "status": "missing_input", "reason": str(error)})
    elif args.mode == "eac2":
        if len(args.attack_types) != 1:
            raise ValueError("E-AC2 parameter tuning takes one attack type per command")
        if not args.experiment or args.rate is None:
            raise ValueError("E-AC2 requires --experiment and --rate for its representative Attack run")
        candidates = defense["e_ac2"]
        grid = itertools.product(
            args.layers or candidates["layers"],
            args.n_components or candidates["n_components"],
            args.size_thresholds or candidates["size_thresholds"],
            args.silhouette_thresholds or candidates["silhouette_thresholds"],
        )
        for layer, n_components, size_threshold, silhouette_threshold in grid:
            spec = {
                "attack_type": args.attack_types[0], "experiment": args.experiment,
                "rate": args.rate, "seed": args.seed or 42,
                "trigger_size": args.trigger_size,
                "trigger_position": args.trigger_position,
                "layer": layer, "n_components": int(n_components),
                "size_threshold": float(size_threshold),
                "silhouette_threshold": float(silhouette_threshold),
            }
            call_args = SimpleNamespace(
                attack_type=spec["attack_type"], experiment=spec["experiment"],
                rate=spec["rate"], seed=spec["seed"],
                trigger_size=spec["trigger_size"], trigger_position=spec["trigger_position"],
                manifest=None, checkpoint=None, dataset_root=None, run_id=None,
                layer=layer, n_components=int(n_components),
                size_threshold=float(size_threshold),
                silhouette_threshold=float(silhouette_threshold),
            )
            cached = completed_detection_metrics(spec)
            if cached is not None:
                print(f"Skipping completed Detection run: {spec}")
                rows.append({**spec, **cached, "status": "already_completed"})
                continue
            try:
                metrics = run_detection(call_args)
                rows.append({**spec, **metrics, "status": "completed"})
            except FileNotFoundError as error:
                missing.append({**spec, "status": "missing_input", "reason": str(error)})
    else:
        if args.attack_types != ["backdoor"]:
            raise ValueError("E-AC4 confirm is designed for Backdoor only")
        if not args.experiment:
            raise ValueError("E-AC4 requires --experiment E-BD4")
        attack = read_yaml(BACKDOOR_CONFIG)
        if args.experiment not in attack["experiments"]:
            raise ValueError(f"Unknown Backdoor experiment {args.experiment}")
        experiment = attack["experiments"][args.experiment]
        if experiment.get("dataset_scope") != "full":
            raise ValueError("E-AC4 detection requires dataset_scope: full")
        if len(args.rates or []) != 2 or len(args.seeds or []) != 3:
            raise ValueError("E-AC4 requires exactly two --rates and three --seeds")
        variants = get_experiment_variants(experiment, attack["attack"]["trigger"])
        selected = [
            variant for variant in variants
            if variant["poisoning_rate"] in [float(rate) for rate in args.rates]
            and variant["seed"] in args.seeds
        ]
        if len(selected) != 6:
            raise ValueError(
                "The selected rates/seeds must match all six variants in the full-data Attack config"
            )
        for variant in selected:
            spec = {
                "attack_type": "backdoor", "experiment": args.experiment,
                "rate": variant["poisoning_rate"], "seed": variant["seed"],
                "trigger_size": variant["trigger_size_px"],
                "trigger_position": variant["trigger_position"],
            }
            call_args = SimpleNamespace(
                attack_type="backdoor", experiment=args.experiment,
                rate=variant["poisoning_rate"], seed=variant["seed"],
                trigger_size=variant["trigger_size_px"],
                trigger_position=variant["trigger_position"],
                manifest=None, checkpoint=None, dataset_root=None, run_id=None,
                layer=None, n_components=None, size_threshold=None,
                silhouette_threshold=None,
            )
            cached = completed_detection_metrics(spec)
            if cached is not None:
                print(f"Skipping completed Detection run: {spec}")
                rows.append({**spec, **cached, "status": "already_completed"})
                continue
            try:
                metrics = run_detection(call_args)
                rows.append({**spec, **metrics, "status": "completed"})
            except FileNotFoundError as error:
                missing.append({**spec, "status": "missing_input", "reason": str(error)})

    results_root = Path(os.environ.get(
        "DP_RESULTS_ROOT", PROJECT_ROOT / "experiments/defenses/results"
    )) / "activation_clustering"
    results_root.mkdir(parents=True, exist_ok=True)
    stage = {
        "eac1": "eac1_detection_matrix",
        "eac2": "eac2_parameter_comparison",
        "eac4": "eac4_detection_matrix",
    }[args.mode]
    for name, values in ((f"{stage}.csv", rows), (f"{stage}_missing.csv", missing)):
        if values:
            with (results_root / name).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(
                    key for row in values for key in row
                )))
                writer.writeheader()
                writer.writerows(values)
    print(f"Completed: {len(rows)} | Missing inputs: {len(missing)}")
    print(f"Summary: {results_root / (stage + '.csv')}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["eac1", "eac2", "eac4"], required=True)
    parser.add_argument("--attack-types", nargs="+", choices=["backdoor", "label_flipping"], default=["backdoor", "label_flipping"])
    parser.add_argument("--experiments", nargs="*", help="E-AC1 experiment IDs; defaults to all configured sweep experiments")
    parser.add_argument("--experiment", help="Representative experiment ID for E-AC2")
    parser.add_argument("--rate", type=float, help="Representative poisoning rate for E-AC2")
    parser.add_argument("--rates", nargs="+", type=float, help="Exactly two full-data rates for E-AC4")
    parser.add_argument("--seeds", nargs="+", type=int, help="Exactly three seeds for E-AC4")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trigger-size", type=int)
    parser.add_argument("--trigger-position", choices=["bottom_right", "top_left", "center"])
    parser.add_argument("--layers", nargs="+")
    parser.add_argument("--n-components", nargs="+", type=int)
    parser.add_argument("--size-thresholds", nargs="+", type=float)
    parser.add_argument("--silhouette-thresholds", nargs="+", type=float)
    return parser.parse_args()


if __name__ == "__main__":
    run_matrix(parse_args())
