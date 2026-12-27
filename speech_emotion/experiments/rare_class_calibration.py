"""Fit an isolated rare-class calibration candidate from MELD dev_cal only.

The deployed predictor is run one utterance at a time for both dev_cal and
dev_val. The candidate changes only class biases; model weights are untouched.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from project_config import MELD_MANIFESTS, MELD_PREPARED_ROOT
from speech_emotion.model.label_mapping import MELD_CLASS_NAMES
from speech_emotion.wav2vec2_model import Wav2Vec2Predictor, load_meld_audio_records

_BIAS_GRID = tuple((power, strength) for power in (0.5, 0.75, 1.0) for strength in (0.5, 1.0, 2.0))


def apply_class_bias(probabilities: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Reweight normalized class probabilities by a centered additive logit bias."""
    probs = np.asarray(probabilities, dtype=np.float64)
    offsets = np.asarray(bias, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != len(MELD_CLASS_NAMES):
        raise ValueError(f"Expected probability rows with {len(MELD_CLASS_NAMES)} classes, got {probs.shape}.")
    if offsets.shape != (len(MELD_CLASS_NAMES),) or not np.isfinite(offsets).all():
        raise ValueError(f"Expected a finite bias vector with {len(MELD_CLASS_NAMES)} entries.")
    if not np.isfinite(probs).all() or np.any(probs < 0.0):
        raise ValueError("Probabilities must be finite and non-negative.")
    totals = probs.sum(axis=1, keepdims=True)
    if np.any(totals <= 0.0):
        raise ValueError("Each probability row must have positive mass.")
    probs = probs / totals
    logits = np.log(np.clip(probs, 1e-12, 1.0)) + offsets
    logits -= logsumexp(logits, axis=1, keepdims=True)
    return np.exp(logits)


def _fit_bias(
    probabilities: np.ndarray,
    labels: np.ndarray,
    *,
    weight_power: float,
    regularization: float,
) -> np.ndarray:
    """Fit class offsets by weighted NLL with an L2 penalty."""
    probs = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(y, minlength=len(MELD_CLASS_NAMES)).astype(np.float64)
    sample_weights = np.power(np.maximum(counts[y], 1.0), -weight_power)
    sample_weights /= sample_weights.mean()
    log_probs = np.log(np.clip(probs, 1e-12, 1.0))
    rows = np.arange(len(y))

    def objective(raw_bias: np.ndarray) -> float:
        bias = raw_bias - raw_bias.mean()
        logits = log_probs + bias
        log_norm = logsumexp(logits, axis=1)
        weighted_nll = np.average(log_norm - logits[rows, y], weights=sample_weights)
        return float(weighted_nll + regularization * np.dot(bias, bias))

    result = minimize(
        objective,
        np.zeros(len(MELD_CLASS_NAMES), dtype=np.float64),
        method="L-BFGS-B",
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise RuntimeError(f"Class-bias optimization returned non-finite parameters: {result.message}")
    fitted = result.x - result.x.mean()
    return fitted.astype(np.float64)


def _macro_f1(labels: np.ndarray, predictions: np.ndarray) -> float:
    return float(
        f1_score(labels, predictions, labels=list(range(len(MELD_CLASS_NAMES))), average="macro", zero_division=0)
    )


def fit_class_bias_candidate(
    probabilities: np.ndarray,
    labels: np.ndarray,
    groups: Sequence[str],
    *,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Select a weighted-NLL bias candidate using grouped CV within dev_cal only."""
    probs = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    group_ids = np.asarray(groups)
    if probs.ndim != 2 or probs.shape[1] != len(MELD_CLASS_NAMES):
        raise ValueError(f"Expected shape (N, {len(MELD_CLASS_NAMES)}), got {probs.shape}.")
    if y.shape != (len(probs),) or group_ids.shape != y.shape or len(y) == 0:
        raise ValueError("Probabilities, labels, and dialogue groups must have the same non-zero length.")
    if len(np.unique(group_ids)) < 5:
        raise ValueError("At least five distinct dialogue groups are required for grouped calibration CV.")
    if not np.isfinite(probs).all() or np.any(probs < 0.0) or np.any(probs.sum(axis=1) <= 0.0):
        raise ValueError("Calibration probabilities must be finite, non-negative, and non-empty.")

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(splitter.split(probs, y, group_ids))
    candidates: list[tuple[float, float] | None] = [None, *_BIAS_GRID]
    best: tuple[float, float] = (-1.0, -1.0)
    selected_bias = np.zeros(len(MELD_CLASS_NAMES), dtype=np.float64)
    selected_name = "identity"
    candidate_scores: list[dict[str, Any]] = []

    for candidate in candidates:
        oof_predictions = np.empty(len(y), dtype=np.int64)
        for train_indices, validation_indices in folds:
            if candidate is None:
                adjusted = probs[validation_indices]
            else:
                weight_power, regularization = candidate
                bias = _fit_bias(
                    probs[train_indices],
                    y[train_indices],
                    weight_power=weight_power,
                    regularization=regularization,
                )
                adjusted = apply_class_bias(probs[validation_indices], bias)
            oof_predictions[validation_indices] = adjusted.argmax(axis=1)

        score = _macro_f1(y, oof_predictions)
        accuracy = float(accuracy_score(y, oof_predictions))
        candidate_scores.append(
            {
                "candidate": "identity" if candidate is None else {
                    "weight_power": candidate[0],
                    "regularization": candidate[1],
                },
                "macro_f1": score,
                "accuracy": accuracy,
            }
        )
        if (score, accuracy) > best:
            best = (score, accuracy)
            if candidate is None:
                selected_bias = np.zeros(len(MELD_CLASS_NAMES), dtype=np.float64)
                selected_name = "identity"
            else:
                weight_power, regularization = candidate
                selected_bias = _fit_bias(
                    probs,
                    y,
                    weight_power=weight_power,
                    regularization=regularization,
                )
                selected_name = f"weighted_nll_power_{weight_power:g}_l2_{regularization:g}"

    return selected_bias, {
        "selection_split": "dev_cal",
        "selection_method": "5-fold StratifiedGroupKFold by dialogue_id",
        "selection_metric": "macro_f1, then accuracy",
        "selected_candidate": selected_name,
        "selected_oof_macro_f1": best[0],
        "selected_oof_accuracy": best[1],
        "candidate_scores": candidate_scores,
        "fit_samples": int(len(y)),
        "fit_class_counts": {
            name: int(np.sum(y == index)) for index, name in enumerate(MELD_CLASS_NAMES)
        },
        "fit_dialogues": int(len(np.unique(group_ids))),
        "delta_bias": selected_bias.tolist(),
    }


def _metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    predictions = probabilities.argmax(axis=1)
    report = classification_report(
        labels,
        predictions,
        labels=list(range(len(MELD_CLASS_NAMES))),
        target_names=list(MELD_CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )
    return {
        "samples": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": _macro_f1(labels, predictions),
        "weighted_f1": float(
            f1_score(labels, predictions, labels=list(range(len(MELD_CLASS_NAMES))), average="weighted", zero_division=0)
        ),
        "class_counts": {
            name: int(np.sum(labels == index)) for index, name in enumerate(MELD_CLASS_NAMES)
        },
        "per_class": {
            name: {
                key: float(report[name][key])
                for key in ("precision", "recall", "f1-score", "support")
            }
            for name in MELD_CLASS_NAMES
        },
        "predicted_counts": {
            name: int(np.sum(predictions == index)) for index, name in enumerate(MELD_CLASS_NAMES)
        },
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=list(range(len(MELD_CLASS_NAMES)))
        ).tolist(),
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_experiment(model_dir: Path, split_json: Path, output_dir: Path, device: str = "cpu") -> dict[str, Any]:
    """Run the deployed predictor on dev_cal/dev_val, fit calibration on dev_cal, and evaluate dev_val once."""
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite experiment output: {output_dir}")
    split = json.loads(split_json.read_text(encoding="utf-8"))
    cal_ids = set(split["cal_sample_ids"])
    val_ids = set(split["val_sample_ids"])
    if cal_ids & val_ids:
        raise ValueError("dev_cal and dev_val sample IDs overlap.")

    with MELD_MANIFESTS.joinpath("dev_manifest.csv").open(newline="", encoding="utf-8-sig") as handle:
        manifest_rows = list(csv.DictReader(handle))
    manifest_by_id = {row["sample_id"]: row for row in manifest_rows}
    if len(manifest_by_id) != len(manifest_rows):
        raise ValueError("MELD dev manifest contains duplicate sample IDs.")

    records = load_meld_audio_records("dev", MELD_PREPARED_ROOT)
    record_by_id = {record["sample_id"]: record for record in records}
    if set(record_by_id) != cal_ids | val_ids:
        raise ValueError(
            "Available dev audio IDs do not exactly match the disjoint calibration/evaluation IDs: "
            f"missing={len((cal_ids | val_ids) - set(record_by_id))}, "
            f"unexpected={len(set(record_by_id) - (cal_ids | val_ids))}."
        )
    cal_records = [record_by_id[sid] for sid in manifest_by_id if sid in cal_ids]
    val_records = [record_by_id[sid] for sid in manifest_by_id if sid in val_ids]
    if len(cal_records) != len(cal_ids) or len(val_records) != len(val_ids):
        raise ValueError("The dev manifest does not contain every calibration/evaluation sample.")

    predictor = Wav2Vec2Predictor(model_dir, device=device, use_calibration=True)
    if predictor.calibration is None:
        raise ValueError("The deployed baseline checkpoint has no calibration artifact.")

    def infer(
        records_to_run: list[dict[str, Any]], split_name: str
    ) -> tuple[np.ndarray, list[dict[str, Any]], list[dict[str, str]]]:
        rows: list[list[float]] = []
        valid_records: list[dict[str, Any]] = []
        rejected_records: list[dict[str, str]] = []
        for index, record in enumerate(records_to_run, start=1):
            try:
                output = predictor.predict_file(record["path"])
            except ValueError as exc:
                reason = str(exc)
                if not reason.startswith("Invalid audio: "):
                    raise
                rejected_records.append({"sample_id": str(record["sample_id"]), "reason": reason})
                continue
            rows.append([float(output["probabilities"][name]) for name in MELD_CLASS_NAMES])
            valid_records.append(record)
            if index % 100 == 0 or index == len(records_to_run):
                print(f"{split_name}: inferred {index}/{len(records_to_run)}", flush=True)
        if not valid_records:
            raise RuntimeError(f"No valid {split_name} audio inputs were accepted by the deployed predictor.")
        if rejected_records:
            print(f"{split_name}: rejected {len(rejected_records)} inputs at the predictor quality gate.", flush=True)
        return np.asarray(rows, dtype=np.float64), valid_records, rejected_records

    started = time.perf_counter()
    cal_probs, cal_records_used, cal_rejected = infer(cal_records, "dev_cal")
    val_probs, val_records_used, val_rejected = infer(val_records, "dev_val")
    inference_seconds = time.perf_counter() - started

    cal_y = np.asarray([record["label"] for record in cal_records_used], dtype=np.int64)
    val_y = np.asarray([record["label"] for record in val_records_used], dtype=np.int64)
    cal_groups = [manifest_by_id[record["sample_id"]]["dialogue_id"] for record in cal_records_used]
    val_ids_ordered = [record["sample_id"] for record in val_records_used]
    cal_ids_ordered = [record["sample_id"] for record in cal_records_used]
    delta_bias, fit_report = fit_class_bias_candidate(cal_probs, cal_y, cal_groups)

    candidate_probs = apply_class_bias(val_probs, delta_bias)
    baseline_metrics = _metrics(val_y, val_probs)
    candidate_metrics = _metrics(val_y, candidate_probs)
    delta_metrics = {
        "accuracy": candidate_metrics["accuracy"] - baseline_metrics["accuracy"],
        "macro_f1": candidate_metrics["macro_f1"] - baseline_metrics["macro_f1"],
        "weighted_f1": candidate_metrics["weighted_f1"] - baseline_metrics["weighted_f1"],
        "per_class_f1": {
            name: candidate_metrics["per_class"][name]["f1-score"]
            - baseline_metrics["per_class"][name]["f1-score"]
            for name in MELD_CLASS_NAMES
        },
    }

    calibration = predictor.calibration
    candidate_calibration = {
        "model": predictor.model_identifier,
        "fit_split": "dev_cal",
        "fit_samples": int(len(cal_y)),
        "method": "deployed_calibration_plus_dev_cal_group_cv_class_bias",
        "classes": list(MELD_CLASS_NAMES),
        "temperature": float(calibration.temperature),
        "bias": (calibration.bias + delta_bias).tolist(),
        "added_bias": delta_bias.tolist(),
        "selection": fit_report,
    }
    checkpoint_path = model_dir / "model.safetensors"
    report = {
        "experiment": "rare_speech_class_bias_calibration",
        "candidate_type": "post-hoc calibration only; no model weights changed",
        "test_split_accessed": False,
        "baseline_model": predictor.model_identifier,
        "model_dir": str(model_dir.resolve()),
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "base_calibration": {
            "method": calibration.method,
            "temperature": float(calibration.temperature),
            "bias": calibration.bias.tolist(),
        },
        "device": str(predictor.device),
        "inference_mode": "Wav2Vec2Predictor.predict_file, one utterance at a time",
        "split_sizes": {
            "dev_cal_manifest_ids": len(cal_ids),
            "dev_cal_inferred": int(len(cal_y)),
            "dev_cal_rejected": cal_rejected,
            "dev_val_manifest_ids": len(val_ids),
            "dev_val_inferred": int(len(val_y)),
            "dev_val_rejected": val_rejected,
        },
        "dev_cal_group_cv": fit_report,
        "dev_val": {
            "baseline": baseline_metrics,
            "candidate": candidate_metrics,
            "delta_candidate_minus_baseline": delta_metrics,
        },
        "inference_seconds": float(inference_seconds),
    }

    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "candidate_calibration.json").write_text(
        json.dumps(candidate_calibration, indent=2), encoding="utf-8"
    )
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(
        output_dir / "dev_probabilities.npz",
        dev_cal_sample_ids=np.asarray(cal_ids_ordered),
        dev_cal_y=cal_y,
        dev_cal_probs=cal_probs,
        dev_val_sample_ids=np.asarray(val_ids_ordered),
        dev_val_y=val_y,
        dev_val_baseline_probs=val_probs,
        dev_val_candidate_probs=candidate_probs,
    )
    print(json.dumps(report["dev_val"], indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Existing deployed Wav2Vec2 checkpoint directory.")
    parser.add_argument("--split-json", type=Path, required=True, help="Dialogue-disjoint dev_cal/dev_val split file.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New, empty experiment output location.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    run_experiment(args.model_dir, args.split_json, args.output_dir, device=args.device)


if __name__ == "__main__":
    main()
