"""Held-out test-slice evaluator for paired human/machine detection outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

SPLIT_NAME = "test"
SPLIT_SALT = "specdetect-xsum-pair-split-v1"
DEFAULT_OUTPUTS_DIR = Path("outputs")
DEFAULT_SCORES_PATH = Path("scoring/scores_test.json")
DEFAULT_TRAIN_SCORES_PATH = Path("scoring/scores_train.json")
EXPECTED_EXPERIMENTS = {
    "xsum_qwen17_whitebox_core": {
        "num_pairs": 32,
        "prompt_tokens": 30,
        "max_new_tokens": 120,
        "max_score_tokens": 256,
        "seed": 13,
        "model_path_contains": "Qwen3-1.7B",
    },
    "xsum_qwen_blackbox_scaled": {
        "num_pairs": 150,
        "prompt_tokens": 30,
        "max_new_tokens": 120,
        "max_score_tokens": 256,
        "seed": 13,
        "source_model_path_contains": "Qwen3-1.7B",
        "proxy_model_path_contains": "Qwen2.5-1.5B-Instruct",
    },
    "xsum_qwen_blackbox_short": {
        "num_pairs": 150,
        "prompt_tokens": 30,
        "max_new_tokens": 30,
        "max_score_tokens": 128,
        "seed": 13,
        "source_model_path_contains": "Qwen3-1.7B",
        "proxy_model_path_contains": "Qwen2.5-1.5B-Instruct",
    },
}


@dataclass(frozen=True)
class ScoreSpec:
    name: str
    key: str
    sign: float = 1.0
    include_energy_metrics: bool = False
    include_contrast_samples: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the held-out test slice.")
    parser.add_argument(
        "--predictions",
        nargs="+",
        default=None,
        help=(
            "One or more JSONL prediction artifacts. If omitted, all "
            "outputs/*/predictions.jsonl files are scored."
        ),
    )
    parser.add_argument(
        "--scores",
        default=str(DEFAULT_SCORES_PATH),
        help="Output path for test-slice scores.",
    )
    parser.add_argument(
        "--outputs-dir",
        default=str(DEFAULT_OUTPUTS_DIR),
        help="Directory searched for predictions.jsonl when no paths are supplied.",
    )
    parser.add_argument(
        "--train-scores",
        default=str(DEFAULT_TRAIN_SCORES_PATH),
        help=(
            "Optional train-slice score file. When present, test scoring is "
            "filtered to the same experiment/method keys scored on train."
        ),
    )
    return parser.parse_args()


def discover_prediction_files(outputs_dir: Path) -> list[Path]:
    paths = sorted(outputs_dir.glob("*/predictions.jsonl"))
    if not paths:
        raise FileNotFoundError(
            f"No prediction artifacts found under {outputs_dir}/. "
            "Pass explicit JSONL paths or run a method first."
        )
    return paths


def load_predictions(path: Path) -> tuple[dict, list[dict]]:
    metadata: dict = {}
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            if item.get("kind") == "metadata":
                metadata = item
            elif item.get("kind") == "prediction":
                rows.append(item)
    if not rows:
        raise ValueError(f"No prediction rows found in {path}")
    labels = {row["label"] for row in rows}
    if labels != {"human", "machine"}:
        raise ValueError(f"Expected human and machine labels, found {sorted(labels)}")
    validate_protocol_metadata(path, metadata)
    validate_prediction_rows(path, metadata, rows)
    return metadata, rows


def validate_protocol_metadata(path: Path, metadata: dict) -> None:
    experiment = str(metadata.get("experiment", path.parent.name))
    expected = EXPECTED_EXPERIMENTS.get(experiment)
    if expected is None:
        return
    for key, expected_value in expected.items():
        if key.endswith("_contains"):
            field = key[: -len("_contains")]
            actual = str(metadata.get(field, ""))
            if str(expected_value) not in actual:
                raise ValueError(
                    f"{path} metadata field {field!r} must contain {expected_value!r}; "
                    f"found {actual!r}"
                )
            continue
        if metadata.get(key) != expected_value:
            raise ValueError(
                f"{path} metadata field {key!r} must be {expected_value!r}; "
                f"found {metadata.get(key)!r}"
            )


def validate_prediction_rows(path: Path, metadata: dict, rows: list[dict]) -> None:
    labels_by_id: dict[object, set[str]] = {}
    seen_rows: set[tuple[object, str]] = set()
    for row in rows:
        pair_id = row.get("id")
        label = row.get("label")
        key = (pair_id, str(label))
        if key in seen_rows:
            raise ValueError(f"{path} contains duplicate prediction row for id/label {key}")
        seen_rows.add(key)
        labels_by_id.setdefault(pair_id, set()).add(str(label))
        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{path} row {key} has missing or empty text")
        if "num_tokens" in row and not finite_numeric(row.get("num_tokens")):
            raise ValueError(f"{path} row {key} has non-finite num_tokens")

    incomplete = [pair_id for pair_id, labels in labels_by_id.items() if labels != {"human", "machine"}]
    if incomplete:
        raise ValueError(f"{path} contains incomplete human/machine pairs: {incomplete[:5]}")

    declared_pairs = metadata.get("num_pairs")
    if declared_pairs is not None and len(labels_by_id) != int(declared_pairs):
        raise ValueError(
            f"{path} declares {declared_pairs} pairs but contains {len(labels_by_id)} paired ids"
        )
    if all(isinstance(pair_id, int) for pair_id in labels_by_id):
        expected_ids = list(range(len(labels_by_id)))
        actual_ids = sorted(labels_by_id)
        if actual_ids != expected_ids:
            raise ValueError(
                f"{path} pair ids must be contiguous 0..{len(labels_by_id) - 1}; "
                f"found first ids {actual_ids[:5]}"
            )


def pair_sort_key(experiment: str, pair_id: object) -> str:
    payload = f"{SPLIT_SALT}|{experiment}|{pair_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def split_rows(metadata: dict, rows: list[dict]) -> list[dict]:
    experiment = str(metadata.get("experiment", "unknown_experiment"))
    pair_ids = sorted({row.get("id") for row in rows}, key=lambda x: pair_sort_key(experiment, x))
    if len(pair_ids) < 2:
        raise ValueError("Need at least two paired ids to form train/test slices.")
    midpoint = len(pair_ids) // 2
    selected = set(pair_ids[midpoint:])
    sliced = [row for row in rows if row.get("id") in selected]
    validate_sliced_rows(sliced)
    return sliced


def validate_sliced_rows(rows: list[dict]) -> None:
    labels_by_id: dict[object, set[str]] = {}
    for row in rows:
        labels_by_id.setdefault(row.get("id"), set()).add(row["label"])
    incomplete = [pair_id for pair_id, labels in labels_by_id.items() if labels != {"human", "machine"}]
    if incomplete:
        raise ValueError(f"Split contains incomplete human/machine pairs: {incomplete[:5]}")
    labels = {row["label"] for row in rows}
    if labels != {"human", "machine"}:
        raise ValueError(f"Split lost a class; labels are {sorted(labels)}")


def finite_numeric(value: object) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def has_finite_key(rows: Iterable[dict], key: str) -> bool:
    return any(finite_numeric(row.get(key)) for row in rows)


def auc_for(rows: list[dict], key: str, sign: float = 1.0) -> float:
    filtered = [row for row in rows if finite_numeric(row.get(key))]
    labels = [1 if row["label"] == "human" else 0 for row in filtered]
    scores = [sign * float(row[key]) for row in filtered]
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        raise ValueError(f"Cannot compute AUC for {key}: only one class present.")

    ranked = sorted(zip(scores, labels), key=lambda item: item[0])
    rank_sum_positive = 0.0
    index = 0
    while index < len(ranked):
        end = index + 1
        while end < len(ranked) and ranked[end][0] == ranked[index][0]:
            end += 1
        average_rank = (index + 1 + end) / 2.0
        rank_sum_positive += average_rank * sum(label for _, label in ranked[index:end])
        index = end

    u_statistic = rank_sum_positive - positives * (positives + 1) / 2.0
    return float(u_statistic / (positives * negatives))


def paired_scores(rows: list[dict], key: str, sign: float = 1.0) -> list[tuple[float, float]]:
    by_id: dict[object, dict[str, float]] = {}
    for row in rows:
        if not finite_numeric(row.get(key)):
            continue
        by_id.setdefault(row.get("id"), {})[row["label"]] = sign * float(row[key])
    return [
        (values["human"], values["machine"])
        for values in by_id.values()
        if "human" in values and "machine" in values
    ]


def pairwise_accuracy(rows: list[dict], key: str, sign: float = 1.0) -> float:
    pairs = paired_scores(rows, key, sign=sign)
    if not pairs:
        raise ValueError(f"Cannot compute pairwise accuracy for {key}: no finite complete pairs.")
    wins = [1.0 if human > machine else 0.5 if human == machine else 0.0 for human, machine in pairs]
    return float(sum(wins) / len(wins))


def paired_effect_size(rows: list[dict], key: str, sign: float = 1.0) -> float:
    pairs = paired_scores(rows, key, sign=sign)
    if len(pairs) < 2:
        raise ValueError(f"Cannot compute paired effect size for {key}: need at least two pairs.")
    deltas = [human - machine for human, machine in pairs]
    mean_delta = sum(deltas) / len(deltas)
    variance = sum((delta - mean_delta) ** 2 for delta in deltas) / (len(deltas) - 1)
    return float(mean_delta / (math.sqrt(variance) + 1e-12))


def valid_pair_fraction(rows: list[dict], key: str, sign: float = 1.0) -> float:
    del sign
    total_pairs = num_pairs(rows)
    if total_pairs == 0:
        raise ValueError(f"Cannot compute valid pair fraction for {key}: no complete pairs.")
    return float(len(paired_scores(rows, key)) / total_pairs)


def group_mean(rows: list[dict], label: str, key: str) -> float:
    values = [float(row[key]) for row in rows if row["label"] == label and finite_numeric(row.get(key))]
    if not values:
        raise ValueError(f"No finite {key} values for label {label}")
    return float(sum(values) / len(values))


def num_pairs(rows: list[dict]) -> int:
    human_ids = {row.get("id") for row in rows if row["label"] == "human"}
    machine_ids = {row.get("id") for row in rows if row["label"] == "machine"}
    return len(human_ids & machine_ids)


def proxy_params_b(metadata: dict) -> float:
    text = json.dumps(metadata, sort_keys=True)
    if "Qwen2.5-1.5" in text:
        return 1.5
    if "Qwen3-1.7" in text or "qwen17" in str(metadata.get("experiment", "")):
        return 1.7
    if "Qwen3-8B" in text or "8B" in text:
        return 8.0
    return float(metadata.get("proxy_params_B", metadata.get("proxy_params_b", 0.0)))


def score_specs(metadata: dict, rows: list[dict]) -> list[ScoreSpec]:
    specs: list[ScoreSpec] = []
    seen: set[str] = set()

    def add(spec: ScoreSpec) -> None:
        if spec.name in seen or not has_finite_key(rows, spec.key):
            return
        seen.add(spec.name)
        specs.append(spec)

    add(ScoreSpec("likelihood_baseline", "mean_log_likelihood", sign=-1.0))
    add(ScoreSpec("specdetect", "specdetect_energy", include_energy_metrics=True))
    add(
        ScoreSpec(
            "specdetectpp",
            "specdetectpp_z",
            include_energy_metrics=True,
            include_contrast_samples=True,
        )
    )

    declared = metadata.get("score_fields", {})
    if isinstance(declared, dict):
        for method_name, config in sorted(declared.items()):
            if isinstance(config, str):
                add(ScoreSpec(str(method_name), config))
            elif isinstance(config, dict):
                key = config.get("key") or config.get("field")
                if key:
                    add(
                        ScoreSpec(
                            str(method_name),
                            str(key),
                            sign=float(config.get("sign", 1.0)),
                        )
                    )

    method_name = metadata.get("method_name") or metadata.get("method")
    score_key = metadata.get("score_key") or metadata.get("prediction_score_key")
    if method_name and score_key:
        add(ScoreSpec(str(method_name), str(score_key), sign=float(metadata.get("score_sign", 1.0))))

    builtin_keys = {"mean_log_likelihood", "specdetect_energy", "specdetectpp_z"}
    for key in sorted(rows[0].keys()):
        if key in builtin_keys or key in {"kind", "id", "label", "text", "num_tokens"}:
            continue
        if not key.endswith(("_score", "_energy", "_z")):
            continue
        if not has_finite_key(rows, key):
            continue
        name = key
        for suffix in ("_detector_score", "_score", "_energy", "_z"):
            if name.endswith(suffix):
                name = name[: -len(suffix)]
                break
        add(ScoreSpec(name, key))

    return specs


def evaluate_prediction_file(path: Path) -> tuple[str, dict]:
    metadata, rows = load_predictions(path)
    sliced = split_rows(metadata, rows)
    experiment = str(metadata.get("experiment", path.parent.name))
    pair_count = num_pairs(sliced)
    results: dict[str, dict] = {}
    human_energy = None
    machine_energy = None
    if has_finite_key(sliced, "specdetect_energy"):
        human_energy = group_mean(sliced, "human", "specdetect_energy")
        machine_energy = group_mean(sliced, "machine", "specdetect_energy")

    for spec in score_specs(metadata, sliced):
        metrics = {
            "auc_human_positive": auc_for(sliced, spec.key, sign=spec.sign),
            "pairwise_accuracy": pairwise_accuracy(sliced, spec.key, sign=spec.sign),
            "paired_effect_size": paired_effect_size(sliced, spec.key, sign=spec.sign),
            "valid_pair_fraction": valid_pair_fraction(sliced, spec.key, sign=spec.sign),
            "num_pairs": pair_count,
            "proxy_params_B": proxy_params_b(metadata),
        }
        if spec.include_energy_metrics and human_energy is not None and machine_energy is not None:
            metrics.update(
                {
                    "mean_human_energy": human_energy,
                    "mean_machine_energy": machine_energy,
                    "energy_gap": human_energy - machine_energy,
                }
            )
        if spec.include_contrast_samples:
            metrics["contrast_samples"] = int(metadata.get("contrast_samples", 0))
        results[spec.name] = metrics
    if not results:
        raise ValueError(f"No score fields found in {path}")
    return experiment, {"results": results}


def train_result_keys(path: Path) -> dict[str, set[str]]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    raw_experiments = data.get("experiments", data)
    result_keys: dict[str, set[str]] = {}
    for experiment, exp_data in raw_experiments.items():
        if isinstance(exp_data, dict) and isinstance(exp_data.get("results"), dict):
            methods = exp_data["results"]
        elif isinstance(exp_data, dict):
            methods = exp_data
        else:
            continue
        result_keys[str(experiment)] = {str(name) for name in methods if not str(name).startswith("_")}
    return result_keys


def enforce_train_key_match(experiments: dict[str, dict], required: dict[str, set[str]]) -> None:
    if not required:
        return
    for experiment, method_names in required.items():
        if experiment not in experiments:
            raise ValueError(
                f"Train scores include experiment {experiment}, but no test predictions scored it."
            )
        results = experiments[experiment]["results"]
        missing = sorted(method_names - set(results))
        if missing:
            raise ValueError(
                f"Train scores include methods missing from test for {experiment}: {missing}"
            )
        experiments[experiment]["results"] = {
            name: results[name] for name in sorted(method_names)
        }


def main() -> None:
    args = parse_args()
    prediction_paths = (
        [Path(p) for p in args.predictions]
        if args.predictions
        else discover_prediction_files(Path(args.outputs_dir))
    )

    experiments: dict[str, dict] = {}
    for path in prediction_paths:
        experiment, scored = evaluate_prediction_file(path)
        if experiment in experiments:
            experiments[experiment]["results"].update(scored["results"])
        else:
            experiments[experiment] = scored

    required_keys = train_result_keys(Path(args.train_scores))
    enforce_train_key_match(experiments, required_keys)

    output = {"slice": SPLIT_NAME, "experiments": experiments}
    scores_path = Path(args.scores)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
