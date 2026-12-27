"""Fit an isolated class-weighted logit head over deployed Wav2Vec2 scores.

The Wav2Vec2 checkpoint is never modified. The new head is fit on MELD train
predictions, selected on dialogue-disjoint dev_cal, and evaluated once on dev_val.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from project_config import MELD_MANIFESTS, MELD_PREPARED_ROOT
from speech_emotion.model.label_mapping import MELD_CLASS_NAMES
from speech_emotion.wav2vec2_model import Wav2Vec2Predictor, load_meld_audio_records


def _validate_labels(labels: np.ndarray, sample_count: int, name: str) -> np.ndarray:
    values = np.asarray(labels, dtype=np.int64)
    if values.shape != (sample_count,) or np.any(values < 0) or np.any(values >= len(MELD_CLASS_NAMES)):
        raise ValueError(f"{name} must contain one canonical class index per probability row.")
    return values


def log_probability_features(probabilities: np.ndarray) -> np.ndarray:
    """Convert valid class probabilities into stable log-probability features."""
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != len(MELD_CLASS_NAMES) or len(probs) == 0:
        raise ValueError(f"Expected a non-empty (N, {len(MELD_CLASS_NAMES)}) probability matrix, got {probs.shape}.")
    if not np.isfinite(probs).all() or np.any(probs < 0.0):
        raise ValueError("Probabilities must be finite and non-negative.")
    totals = probs.sum(axis=1, keepdims=True)
    if np.any(totals <= 0.0):
        raise ValueError("Each probability row must have positive mass.")
    normalized = probs / totals
    return np.log(np.clip(normalized, 1e-12, 1.0))


def _metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    y = _validate_labels(labels, len(probabilities), "labels")
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.shape != (len(y), len(MELD_CLASS_NAMES)) or not np.isfinite(probs).all():
        raise ValueError("Metric probabilities must be finite and match the canonical class shape.")
    predictions = probs.argmax(axis=1)
    names = list(MELD_CLASS_NAMES)
    report = classification_report(
        y,
        predictions,
        labels=list(range(len(names))),
        target_names=names,
        output_dict=True,
        zero_division=0,
    )
    return {
        "samples": int(len(y)),
        "accuracy": float(accuracy_score(y, predictions)),
        "macro_f1": float(f1_score(y, predictions, labels=list(range(len(names))), average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y, predictions, labels=list(range(len(names))), average="weighted", zero_division=0)
        ),
        "class_counts": {name: int(np.sum(y == index)) for index, name in enumerate(names)},
        "predicted_counts": {name: int(np.sum(predictions == index)) for index, name in enumerate(names)},
        "per_class": {
            name: {
                key: float(report[name][key])
                for key in ("precision", "recall", "f1-score", "support")
            }
            for name in names
        },
        "confusion_matrix": confusion_matrix(y, predictions, labels=list(range(len(names)))).tolist(),
    }


def fit_class_weighted_candidate(
    train_probabilities: np.ndarray,
    train_labels: np.ndarray,
    dev_cal_probabilities: np.ndarray,
    dev_cal_labels: np.ndarray,
    *,
    c_values: Sequence[float] = (0.001, 0.01, 0.1, 1.0, 10.0),
    seed: int = 42,
) -> tuple[LogisticRegression, dict[str, Any]]:
    """Fit class-balanced logistic heads on train and choose C using dev_cal macro-F1."""
    train_features = log_probability_features(train_probabilities)
    cal_features = log_probability_features(dev_cal_probabilities)
    train_y = _validate_labels(train_labels, len(train_features), "train_labels")
    cal_y = _validate_labels(dev_cal_labels, len(cal_features), "dev_cal_labels")
    if set(np.unique(train_y)) != set(range(len(MELD_CLASS_NAMES))):
        raise ValueError("Training data must include every canonical emotion class.")
    choices = tuple(float(value) for value in c_values)
    if not choices or any(not np.isfinite(value) or value <= 0.0 for value in choices):
        raise ValueError("c_values must contain finite positive values.")

    best_score = (-1.0, -1.0)
    best_model: LogisticRegression | None = None
    candidate_scores: list[dict[str, Any]] = []
    for c_value in choices:
        model = LogisticRegression(
            C=c_value,
            class_weight="balanced",
            solver="lbfgs",
            max_iter=1000,
            random_state=seed,
        )
        model.fit(train_features, train_y)
        if not np.array_equal(model.classes_, np.arange(len(MELD_CLASS_NAMES))):
            raise RuntimeError(f"Fitted candidate has unexpected class order: {model.classes_.tolist()}")
        cal_probs = model.predict_proba(cal_features)
        cal_metrics = _metrics(cal_y, cal_probs)
        score = (cal_metrics["macro_f1"], cal_metrics["accuracy"])
        candidate_scores.append(
            {
                "C": c_value,
                "dev_cal_macro_f1": score[0],
                "dev_cal_accuracy": score[1],
            }
        )
        if score > best_score:
            best_score = score
            best_model = model

    if best_model is None:
        raise RuntimeError("No class-weighted candidate was fit.")
    return best_model, {
        "fit_split": "train",
        "selection_split": "dev_cal",
        "selection_metric": "macro_f1, then accuracy",
        "class_weight": "balanced",
        "selected_C": float(best_model.C),
        "selected_dev_cal_macro_f1": best_score[0],
        "selected_dev_cal_accuracy": best_score[1],
        "train_samples": int(len(train_y)),
        "train_class_counts": {
            name: int(np.sum(train_y == index)) for index, name in enumerate(MELD_CLASS_NAMES)
        },
        "dev_cal_samples": int(len(cal_y)),
        "candidate_scores": candidate_scores,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_train_records(
    records: list[dict[str, Any]],
    *,
    max_per_class: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Reproducibly downsample frequent train classes while retaining every rare-class item."""
    if max_per_class <= 0:
        raise ValueError("max_per_class must be positive.")
    rng = np.random.default_rng(seed)
    class_indices: dict[int, list[int]] = {index: [] for index in range(len(MELD_CLASS_NAMES))}
    for index, record in enumerate(records):
        label = int(record["label"])
        if label not in class_indices:
            raise ValueError(f"Training record has non-canonical label index {label}.")
        class_indices[label].append(index)
    selected_indices: set[int] = set()
    for indices in class_indices.values():
        if len(indices) <= max_per_class:
            selected_indices.update(indices)
        else:
            selected_indices.update(
                int(index) for index in rng.choice(indices, size=max_per_class, replace=False)
            )
    return [record for index, record in enumerate(records) if index in selected_indices]


def _infer_records(
    predictor: Wav2Vec2Predictor,
    records: list[dict[str, Any]],
    split_name: str,
) -> tuple[np.ndarray, np.ndarray, list[str], list[dict[str, str]]]:
    probabilities: list[list[float]] = []
    labels: list[int] = []
    sample_ids: list[str] = []
    rejected: list[dict[str, str]] = []
    for index, record in enumerate(records, start=1):
        try:
            result = predictor.predict_file(Path(record["path"]))
        except ValueError as exc:
            reason = str(exc)
            if not reason.startswith("Invalid audio: "):
                raise
            rejected.append({"sample_id": str(record["sample_id"]), "reason": reason})
        else:
            probabilities.append([float(result["probabilities"][name]) for name in MELD_CLASS_NAMES])
            labels.append(int(record["label"]))
            sample_ids.append(str(record["sample_id"]))
        if index % 100 == 0 or index == len(records):
            print(f"{split_name}: processed {index}/{len(records)}", flush=True)
    if not probabilities:
        raise RuntimeError(f"No valid {split_name} audio inputs were accepted by the deployed predictor.")
    if rejected:
        print(f"{split_name}: rejected {len(rejected)} audio inputs at the predictor quality gate.", flush=True)
    return (
        np.asarray(probabilities, dtype=np.float64),
        np.asarray(labels, dtype=np.int64),
        sample_ids,
        rejected,
    )


def run_experiment(
    model_dir: Path,
    split_json: Path,
    output_dir: Path,
    *,
    device: str = "cpu",
    c_values: Sequence[float] = (0.001, 0.01, 0.1, 1.0, 10.0),
    max_train_per_class: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit on train, select on dev_cal, and evaluate baseline/candidate on dev_val once."""
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing experiment output: {output_dir}")
    split = json.loads(split_json.read_text(encoding="utf-8"))
    cal_ids = set(split["cal_sample_ids"])
    val_ids = set(split["val_sample_ids"])
    if not cal_ids or not val_ids or cal_ids & val_ids:
        raise ValueError("dev_cal and dev_val must be non-empty and sample-disjoint.")

    manifest_path = MELD_MANIFESTS / "dev_manifest.csv"
    with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
        dev_manifest = list(csv.DictReader(handle))
    manifest_by_id = {row["sample_id"]: row for row in dev_manifest}
    if len(manifest_by_id) != len(dev_manifest):
        raise ValueError("MELD dev manifest contains duplicate sample IDs.")
    if not cal_ids | val_ids <= set(manifest_by_id):
        raise ValueError("Split JSON contains IDs absent from the MELD dev manifest.")
    cal_dialogues = {manifest_by_id[sid]["dialogue_id"] for sid in cal_ids}
    val_dialogues = {manifest_by_id[sid]["dialogue_id"] for sid in val_ids}
    if cal_dialogues & val_dialogues:
        raise ValueError("dev_cal and dev_val overlap by dialogue.")

    all_train_records = load_meld_audio_records("train", MELD_PREPARED_ROOT)
    train_records = select_train_records(
        all_train_records,
        max_per_class=max_train_per_class,
        seed=seed,
    )
    dev_records = load_meld_audio_records("dev", MELD_PREPARED_ROOT)
    if {r["sample_id"] for r in train_records} & (cal_ids | val_ids):
        raise ValueError("Train and development sample IDs overlap.")
    if {r["sample_id"] for r in dev_records} != cal_ids | val_ids:
        raise ValueError("Available dev audio IDs do not exactly match the split JSON.")
    records_by_id = {record["sample_id"]: record for record in dev_records}
    cal_records = [records_by_id[row["sample_id"]] for row in dev_manifest if row["sample_id"] in cal_ids]
    val_records = [records_by_id[row["sample_id"]] for row in dev_manifest if row["sample_id"] in val_ids]
    if len(cal_records) != len(cal_ids) or len(val_records) != len(val_ids):
        raise ValueError("The dev manifest does not contain every split ID.")

    predictor = Wav2Vec2Predictor(model_dir, device=device, use_calibration=True)
    if predictor.calibration is None:
        raise ValueError("The deployed baseline checkpoint has no calibration artifact.")

    started = time.perf_counter()
    train_probs, train_y, train_sample_ids, train_rejected = _infer_records(
        predictor, train_records, "train"
    )
    cal_probs, cal_y, cal_sample_ids, cal_rejected = _infer_records(
        predictor, cal_records, "dev_cal"
    )
    baseline_cal_metrics = _metrics(cal_y, cal_probs)
    candidate_model, selection_report = fit_class_weighted_candidate(
        train_probs,
        train_y,
        cal_probs,
        cal_y,
        c_values=c_values,
    )
    candidate_cal_probs = candidate_model.predict_proba(log_probability_features(cal_probs))
    candidate_cal_metrics = _metrics(cal_y, candidate_cal_probs)

    val_probs, val_y, val_sample_ids, val_rejected = _infer_records(
        predictor, val_records, "dev_val"
    )
    candidate_val_probs = candidate_model.predict_proba(log_probability_features(val_probs))
    baseline_val_metrics = _metrics(val_y, val_probs)
    candidate_val_metrics = _metrics(val_y, candidate_val_probs)
    inference_seconds = time.perf_counter() - started

    checkpoint_path = model_dir / "model.safetensors"
    report = {
        "experiment": "class_weighted_logit_head",
        "candidate_type": "class-balanced logistic head over deployed predictor log-probabilities",
        "baseline_model": predictor.model_identifier,
        "model_dir": str(model_dir.resolve()),
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "inference_mode": "Wav2Vec2Predictor.predict_file, one utterance at a time",
        "candidate_selection": selection_report,
        "split_sizes": {
            "train_manifest_audio": len(all_train_records),
            "train_selected_for_fit": len(train_records),
            "train_max_per_class": max_train_per_class,
            "train_selection_seed": seed,
            "train_inferred": int(len(train_y)),
            "train_rejected": train_rejected,
            "dev_cal_manifest_ids": len(cal_ids),
            "dev_cal_inferred": int(len(cal_y)),
            "dev_cal_rejected": cal_rejected,
            "dev_val_manifest_ids": len(val_ids),
            "dev_val_inferred": int(len(val_y)),
            "dev_val_rejected": val_rejected,
        },
        "dev_cal_selection_comparison": {
            "baseline": baseline_cal_metrics,
            "selected_candidate": candidate_cal_metrics,
        },
        "dev_val": {
            "baseline": baseline_val_metrics,
            "candidate": candidate_val_metrics,
            "delta_candidate_minus_baseline": {
                "accuracy": candidate_val_metrics["accuracy"] - baseline_val_metrics["accuracy"],
                "macro_f1": candidate_val_metrics["macro_f1"] - baseline_val_metrics["macro_f1"],
                "weighted_f1": candidate_val_metrics["weighted_f1"] - baseline_val_metrics["weighted_f1"],
                "per_class_f1": {
                    name: candidate_val_metrics["per_class"][name]["f1-score"]
                    - baseline_val_metrics["per_class"][name]["f1-score"]
                    for name in MELD_CLASS_NAMES
                },
            },
        },
        "inference_seconds": float(inference_seconds),
    }
    candidate_artifact = {
        "method": "sklearn.linear_model.LogisticRegression",
        "input_features": "log(clipped, row-normalized deployed probabilities)",
        "classes": list(MELD_CLASS_NAMES),
        "class_weight": "balanced",
        "solver": "lbfgs",
        "max_iter": 1000,
        "selected_C": float(candidate_model.C),
        "train_max_per_class": max_train_per_class,
        "train_selection_seed": seed,
        "coef": candidate_model.coef_.tolist(),
        "intercept": candidate_model.intercept_.tolist(),
        "selection": selection_report,
    }

    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "candidate_head.json").write_text(
        json.dumps(candidate_artifact, indent=2), encoding="utf-8"
    )
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(
        output_dir / "probabilities.npz",
        train_sample_ids=np.asarray(train_sample_ids),
        train_y=train_y,
        train_baseline_probs=train_probs,
        dev_cal_sample_ids=np.asarray(cal_sample_ids),
        dev_cal_y=cal_y,
        dev_cal_baseline_probs=cal_probs,
        dev_cal_candidate_probs=candidate_cal_probs,
        dev_val_sample_ids=np.asarray(val_sample_ids),
        dev_val_y=val_y,
        dev_val_baseline_probs=val_probs,
        dev_val_candidate_probs=candidate_val_probs,
    )
    print(json.dumps(report["dev_val"], indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Existing deployed Wav2Vec2 checkpoint directory.")
    parser.add_argument("--split-json", type=Path, required=True, help="Dialogue-disjoint dev_cal/dev_val split file.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New, empty experiment output location.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-per-class", type=int, default=500)
    parser.add_argument("--c-values", type=float, nargs="+", default=[0.001, 0.01, 0.1, 1.0, 10.0])
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("--threads must be positive.")
    import torch

    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    run_experiment(
        args.model_dir,
        args.split_json,
        args.output_dir,
        device=args.device,
        c_values=args.c_values,
        max_train_per_class=args.max_train_per_class,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
