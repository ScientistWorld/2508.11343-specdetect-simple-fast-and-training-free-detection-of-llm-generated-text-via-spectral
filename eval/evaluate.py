"""Reusable evaluation for SpecDetect-style detection outputs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate detection predictions.")
    parser.add_argument(
        "--predictions",
        nargs="+",
        default=["outputs/specdetect_qwen_xsum/predictions.jsonl"],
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
    y_true = np.asarray([1 if row["label"] == "human" else 0 for row in filtered])
    scores = np.asarray([sign * float(row[key]) for row in filtered])
    if len(set(y_true.tolist())) < 2:
        raise ValueError(f"Cannot compute AUC for {key}: only one class present.")
    return float(roc_auc_score(y_true, scores))


def group_mean(rows: list[dict], label: str, key: str) -> float:
    values = [float(row[key]) for row in rows if row["label"] == label]
    return float(np.mean(values))


def main() -> None:
    args = parse_args()
    experiments = {}
    for prediction_arg in args.predictions:
        predictions_path = Path(prediction_arg)
        metadata, rows = load_predictions(predictions_path)

        human_energy = group_mean(rows, "human", "specdetect_energy")
        machine_energy = group_mean(rows, "machine", "specdetect_energy")
        num_pairs = min(
            sum(1 for row in rows if row["label"] == "human"),
            sum(1 for row in rows if row["label"] == "machine"),
        )
        experiment = metadata.get("experiment", "xsum_qwen17_whitebox_core")

        results = {
            "likelihood_baseline": {
                "auc_human_positive": auc_for(
                    rows, "mean_log_likelihood", sign=-1.0
                ),
                "num_pairs": num_pairs,
                "proxy_params_B": 1.5 if "Qwen2.5" in str(metadata) else 1.7,
            },
            "specdetect": {
                "auc_human_positive": auc_for(rows, "specdetect_energy", sign=1.0),
                "mean_human_energy": human_energy,
                "mean_machine_energy": machine_energy,
                "energy_gap": human_energy - machine_energy,
                "num_pairs": num_pairs,
                "proxy_params_B": 1.5 if "Qwen2.5" in str(metadata) else 1.7,
            },
        }
        if any(row.get("specdetectpp_z") is not None for row in rows):
            results["specdetectpp"] = {
                "auc_human_positive": auc_for(rows, "specdetectpp_z", sign=1.0),
                "mean_human_energy": human_energy,
                "mean_machine_energy": machine_energy,
                "energy_gap": human_energy - machine_energy,
                "contrast_samples": int(metadata.get("contrast_samples", 0)),
                "num_pairs": num_pairs,
                "proxy_params_B": 1.5 if "Qwen2.5" in str(metadata) else 1.7,
            }
        experiments[experiment] = {"results": results}

    output = {"experiments": experiments}
    scores_path = Path(args.scores)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
