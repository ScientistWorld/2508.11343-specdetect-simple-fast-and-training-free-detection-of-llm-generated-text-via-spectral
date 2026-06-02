"""Reusable evaluation for paired human-vs-machine detection outputs.

The evaluator consumes prediction artifacts written by a method implementation.
It never regenerates text or recomputes detector scores from raw text.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate detection predictions.")
    parser.add_argument(
        "--predictions",
        nargs="+",
        default=[
            "outputs/specdetect_qwen_xsum_blackbox_scaled/predictions.jsonl",
            "outputs/specdetect_qwen_xsum_blackbox_short/predictions.jsonl",
        ],
        help="One or more JSONL files written by method implementations.",
    )
    parser.add_argument(
        "--scores",
        default="scoring/scores.json",
        help="Output scores.json path.",
    )
    return parser.parse_args()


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
    return metadata, rows


def auc_for(rows: list[dict], key: str, sign: float = 1.0) -> float:
    filtered = [
        row
        for row in rows
        if key in row and row[key] is not None and math.isfinite(float(row[key]))
    ]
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


def finite_numeric(value: object) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def has_finite_key(rows: list[dict], key: str) -> bool:
    return any(finite_numeric(row.get(key)) for row in rows)


def paired_scores(rows: list[dict], key: str, sign: float = 1.0) -> list[tuple[float, float]]:
    by_id: dict[object, dict[str, float]] = {}
    for row in rows:
        if finite_numeric(row.get(key)):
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


def num_pairs(rows: list[dict]) -> int:
    human_ids = {row.get("id") for row in rows if row["label"] == "human"}
    machine_ids = {row.get("id") for row in rows if row["label"] == "machine"}
    return len(human_ids & machine_ids)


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


def proxy_params_b(metadata: dict) -> float:
    text = json.dumps(metadata, sort_keys=True)
    if "Qwen2.5-1.5" in text:
        return 1.5
    if "Qwen3-1.7" in text or "qwen17" in str(metadata.get("experiment", "")):
        return 1.7
    if "Qwen3-8B" in text or "8B" in text:
        return 8.0
    return float(metadata.get("proxy_params_B", metadata.get("proxy_params_b", 0.0)))


def base_metrics(
    rows: list[dict],
    key: str,
    sign: float,
    metadata: dict,
) -> dict[str, float | int]:
    return {
        "auc_human_positive": auc_for(rows, key, sign=sign),
        "pairwise_accuracy": pairwise_accuracy(rows, key, sign=sign),
        "paired_effect_size": paired_effect_size(rows, key, sign=sign),
        "valid_pair_fraction": valid_pair_fraction(rows, key, sign=sign),
        "num_pairs": num_pairs(rows),
        "proxy_params_B": proxy_params_b(metadata),
    }


def add_energy_metrics(metrics: dict, rows: list[dict]) -> None:
    human_energy = group_mean(rows, "human", "specdetect_energy")
    machine_energy = group_mean(rows, "machine", "specdetect_energy")
    metrics.update(
        {
            "mean_human_energy": human_energy,
            "mean_machine_energy": machine_energy,
            "energy_gap": human_energy - machine_energy,
        }
    )


def main() -> None:
    args = parse_args()
    experiments = {}
    for prediction_arg in args.predictions:
        predictions_path = Path(prediction_arg)
        metadata, rows = load_predictions(predictions_path)

        experiment = metadata.get("experiment", "xsum_qwen17_whitebox_core")

        results = {
            "likelihood_baseline": base_metrics(
                rows, "mean_log_likelihood", -1.0, metadata
            )
        }
        if has_finite_key(rows, "specdetect_energy"):
            results["specdetect"] = base_metrics(
                rows, "specdetect_energy", 1.0, metadata
            )
            add_energy_metrics(results["specdetect"], rows)
        if has_finite_key(rows, "specdetectpp_z"):
            results["specdetectpp"] = base_metrics(
                rows, "specdetectpp_z", 1.0, metadata
            )
            add_energy_metrics(results["specdetectpp"], rows)
            results["specdetectpp"]["contrast_samples"] = int(
                metadata.get("contrast_samples", 0)
            )
        experiments[experiment] = {"results": results}

    output = {"experiments": experiments}
    scores_path = Path(args.scores)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
