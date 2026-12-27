"""Fit an isolated class-balanced face-probability head using dev_cal only."""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from api.config import PRIMARY_RESNET_V2_SHA256
from facial_emotion.config import EMOTION_CLASSES
from facial_emotion.resnet_predictor import ResNetFacialEmotionPredictor
from project_config import MELD_ANNOTATIONS, MELD_MANIFESTS, MELD_MEDIA_ROOT


_DIALOGUE_PATTERN = re.compile(r"_dia(\d+)_utt")


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    y = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=np.float64)
    indices = list(range(len(EMOTION_CLASSES)))
    if probs.shape != (len(y), len(indices)) or len(y) == 0:
        raise ValueError(f"Expected non-empty labels and probabilities with shape (N, {len(indices)}).")
    if not np.isfinite(probs).all() or np.any(probs < 0.0):
        raise ValueError("Probabilities must be finite and non-negative.")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("Every probability row must sum to 1.")
    predictions = probs.argmax(axis=1)
    report = classification_report(
        y,
        predictions,
        labels=indices,
        target_names=list(EMOTION_CLASSES),
        output_dict=True,
        zero_division=0,
    )
    return {
        "samples": int(len(y)),
        "accuracy": float(accuracy_score(y, predictions)),
        "macro_f1": float(f1_score(y, predictions, labels=indices, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, predictions, labels=indices, average="weighted", zero_division=0)),
        "class_counts": {name: int(np.sum(y == i)) for i, name in enumerate(EMOTION_CLASSES)},
        "predicted_counts": {name: int(np.sum(predictions == i)) for i, name in enumerate(EMOTION_CLASSES)},
        "per_class": {
            name: {
                key: float(report[name][key])
                for key in ("precision", "recall", "f1-score", "support")
            }
            for name in EMOTION_CLASSES
        },
        "confusion_matrix": confusion_matrix(y, predictions, labels=indices).tolist(),
    }


def _features(probabilities: np.ndarray) -> np.ndarray:
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != len(EMOTION_CLASSES):
        raise ValueError("Expected (N, 7) probabilities in canonical MELD class order.")
    if not np.isfinite(probs).all() or np.any(probs < 0.0):
        raise ValueError("Input probabilities must be finite and non-negative.")
    totals = probs.sum(axis=1, keepdims=True)
    if np.any(totals <= 0.0):
        raise ValueError("Each probability row must have positive mass.")
    return np.log(np.clip(probs / totals, 1e-12, 1.0))


def _fit(C: float, features: np.ndarray, labels: np.ndarray, seed: int) -> LogisticRegression:
    model = LogisticRegression(
        C=C,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=1000,
        random_state=seed,
    )
    model.fit(features, labels)
    if not np.array_equal(model.classes_, np.arange(len(EMOTION_CLASSES))):
        raise RuntimeError(f"Face candidate learned an unexpected class set: {model.classes_.tolist()}")
    return model


def run_experiment(
    *,
    model_path: Path,
    split_json: Path,
    val_artifact_dir: Path,
    output_dir: Path,
    device: str = "cpu",
    c_values: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0, 10.0),
    seed: int = 42,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite face candidate output: {output_dir}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Facial checkpoint not found: {model_path}")
    if not c_values or any(not np.isfinite(c) or c <= 0 for c in c_values):
        raise ValueError("c_values must contain finite positive values.")

    split = json.loads(split_json.read_text(encoding="utf-8"))
    cal_ids = set(split["cal_sample_ids"])
    val_ids = set(split["val_sample_ids"])
    if not cal_ids or not val_ids or cal_ids & val_ids:
        raise ValueError("dev_cal and dev_val IDs must be non-empty and sample-disjoint.")

    annotations = _read_rows(MELD_ANNOTATIONS / "dev_sent_emo.csv")
    manifest = _read_rows(MELD_MANIFESTS / "dev_manifest.csv")
    annotation_by_id = {
        f"dev_dia{int(row['Dialogue_ID'])}_utt{int(row['Utterance_ID'])}": row
        for row in annotations
    }
    manifest_by_id = {row["sample_id"]: row for row in manifest}
    if set(annotation_by_id) != set(manifest_by_id):
        raise ValueError("Dev annotation IDs do not match manifest IDs.")
    if not (cal_ids | val_ids) <= set(annotation_by_id):
        raise ValueError("Split file contains IDs absent from dev annotations.")

    dialogue_by_id: dict[str, str] = {}
    for sample_id in cal_ids | val_ids:
        match = _DIALOGUE_PATTERN.search(sample_id)
        if match is None:
            raise ValueError(f"Cannot extract dialogue ID from {sample_id}.")
        dialogue_by_id[sample_id] = match.group(1)
    if {dialogue_by_id[sid] for sid in cal_ids} & {dialogue_by_id[sid] for sid in val_ids}:
        raise ValueError("dev_cal and dev_val overlap by dialogue.")

    cal_rows = [manifest_by_id[sid] for sid in sorted(cal_ids)]
    cal_records = []
    for row in cal_rows:
        sample_id = row["sample_id"]
        expected = annotation_by_id[sample_id]["Emotion"].strip().lower()
        if row["emotion"].strip().lower() != expected or expected not in EMOTION_CLASSES:
            raise ValueError(f"Annotation/manifest label mismatch for {sample_id}.")
        video_path = MELD_MEDIA_ROOT / row["video_path"]
        if not video_path.is_file() or video_path.stat().st_size <= 0:
            raise FileNotFoundError(f"Missing or empty dev_cal video: {video_path}")
        cal_records.append(
            {
                "sample_id": sample_id,
                "dialogue_id": dialogue_by_id[sample_id],
                "label": EMOTION_CLASSES.index(expected),
                "video_path": video_path,
            }
        )

    predictor = ResNetFacialEmotionPredictor(
        model_path=model_path,
        expected_sha256=PRIMARY_RESNET_V2_SHA256,
        fallback_model_path=None,
        fallback_expected_sha256=None,
        device=device,
        strict_fp32=True,
        default_pooling="raw_all_detections_mean_prob",
        n_sample_frames=8,
        use_calibration=True,
    )
    cal_probs: list[list[float]] = []
    cal_y: list[int] = []
    cal_sample_ids: list[str] = []
    failures: list[dict[str, str]] = []
    diagnostics: list[dict[str, Any]] = []
    started = time.perf_counter()
    for index, record in enumerate(cal_records, start=1):
        try:
            result = predictor.predict_video(record["video_path"])
        except ValueError as exc:
            if not str(exc).startswith("No detectable faces found"):
                raise
            failures.append({"sample_id": record["sample_id"], "reason": str(exc)})
        else:
            cal_probs.append([float(result["probabilities"][name]) for name in EMOTION_CLASSES])
            cal_y.append(record["label"])
            cal_sample_ids.append(record["sample_id"])
            diagnostics.append(
                {
                    "sample_id": record["sample_id"],
                    "num_faces": result["num_faces"],
                    "num_sampled_frames": result["num_sampled_frames"],
                    "face_detection_coverage": result["face_detection_coverage"],
                    "prediction_entropy": result["prediction_entropy"],
                }
            )
        if index % 50 == 0 or index == len(cal_records):
            print(f"dev_cal videos processed: {index}/{len(cal_records)}", flush=True)

    x_cal = _features(np.asarray(cal_probs, dtype=np.float64))
    y_cal = np.asarray(cal_y, dtype=np.int64)
    groups = np.asarray([dialogue_by_id[sid] for sid in cal_sample_ids])
    n_splits = min(5, len(set(groups)))
    if n_splits < 2:
        raise ValueError("At least two dev_cal dialogues are needed for grouped CV.")
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    cv_splits = list(cv.split(x_cal, y_cal, groups))
    candidate_scores = []
    best: tuple[float, float] = (-1.0, -1.0)
    selected_C: float | None = None
    for C in c_values:
        oof = np.zeros((len(y_cal), len(EMOTION_CLASSES)), dtype=np.float64)
        assigned = np.zeros(len(y_cal), dtype=bool)
        for train_indices, held_indices in cv_splits:
            model = _fit(float(C), x_cal[train_indices], y_cal[train_indices], seed)
            oof[held_indices] = model.predict_proba(x_cal[held_indices])
            assigned[held_indices] = True
        if not assigned.all():
            raise RuntimeError("Grouped dev_cal cross-validation did not predict every row.")
        scores = _metrics(y_cal, oof)
        score = (scores["macro_f1"], scores["accuracy"])
        candidate_scores.append({"C": float(C), "grouped_oof": scores})
        if score > best:
            best = score
            selected_C = float(C)

    if selected_C is None:
        raise RuntimeError("No class-weighted face candidate was selected.")
    final_model = _fit(selected_C, x_cal, y_cal, seed)
    cal_baseline = _metrics(y_cal, np.asarray(cal_probs))
    cal_oof_selected = next(item["grouped_oof"] for item in candidate_scores if item["C"] == selected_C)

    val_data_path = val_artifact_dir / "probabilities.npz"
    val_records_path = val_artifact_dir / "video_predictions.jsonl"
    if not val_data_path.is_file() or not val_records_path.is_file():
        raise FileNotFoundError("Existing dev_val facial baseline artifacts are required.")
    with np.load(val_data_path, allow_pickle=False) as archive:
        val_ids_ordered = [str(value) for value in archive["sample_ids"].tolist()]
        val_y = np.asarray(archive["y_true"], dtype=np.int64)
        val_probs = np.asarray(archive["probabilities"], dtype=np.float64)
    if set(val_ids_ordered) - val_ids or len(val_ids_ordered) != len(set(val_ids_ordered)):
        raise ValueError("Saved facial dev_val IDs are not unique members of the official dev_val split.")
    expected_val = np.asarray(
        [EMOTION_CLASSES.index(annotation_by_id[sid]["Emotion"].strip().lower()) for sid in val_ids_ordered],
        dtype=np.int64,
    )
    if not np.array_equal(expected_val, val_y):
        raise ValueError("Saved face dev_val labels do not match MELD dev annotations.")
    baseline_val = _metrics(val_y, val_probs)
    candidate_val_probs = final_model.predict_proba(_features(val_probs))
    candidate_val = _metrics(val_y, candidate_val_probs)
    delta = {
        "accuracy": candidate_val["accuracy"] - baseline_val["accuracy"],
        "macro_f1": candidate_val["macro_f1"] - baseline_val["macro_f1"],
        "weighted_f1": candidate_val["weighted_f1"] - baseline_val["weighted_f1"],
        "per_class_f1": {
            name: candidate_val["per_class"][name]["f1-score"] - baseline_val["per_class"][name]["f1-score"]
            for name in EMOTION_CLASSES
        },
    }

    report = {
        "experiment": "class_weighted_face_probability_head",
        "candidate_type": "class-balanced logistic head over calibrated deployed face log-probabilities",
        "baseline_checkpoint": str(predictor.path.resolve()),
        "baseline_checkpoint_sha256": predictor.checkpoint_sha256,
        "baseline_model_identifier": predictor.model_identifier,
        "calibration_method": predictor.calibration.method if predictor.calibration is not None else None,
        "classes": list(EMOTION_CLASSES),
        "fit_split": "dev_cal",
        "selection_split": "grouped_oof_within_dev_cal",
        "evaluation_split": "dev_val_reused_non_pristine",
        "selection_or_fitting_on_dev_val": False,
        "split_independence": {
            "dev_cal_ids": len(cal_ids),
            "dev_val_ids": len(val_ids),
            "dev_cal_inferred_with_faces": len(cal_y),
            "dev_cal_no_face_failures": failures,
            "dialogue_overlap": 0,
            "dev_val_predictions_loaded_from": str(val_data_path.resolve()),
        },
        "selection": {
            "method": "StratifiedGroupKFold by dialogue",
            "folds": n_splits,
            "class_weight": "balanced",
            "selected_C": selected_C,
            "selected_grouped_oof_macro_f1": cal_oof_selected["macro_f1"],
            "selected_grouped_oof_accuracy": cal_oof_selected["accuracy"],
            "candidate_scores": candidate_scores,
        },
        "dev_cal": {
            "baseline_in_sample": cal_baseline,
            "candidate_selection_oof": cal_oof_selected,
        },
        "dev_val": {
            "baseline": baseline_val,
            "candidate": candidate_val,
            "delta_candidate_minus_baseline": delta,
        },
        "dev_cal_detection_diagnostics": diagnostics,
        "inference_seconds": time.perf_counter() - started,
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "candidate_head.json").write_text(
        json.dumps(
            {
                "method": "sklearn.linear_model.LogisticRegression",
                "input_features": "log(clipped, row-normalized calibrated probabilities)",
                "classes": list(EMOTION_CLASSES),
                "class_weight": "balanced",
                "solver": "lbfgs",
                "selected_C": selected_C,
                "coef": final_model.coef_.tolist(),
                "intercept": final_model.intercept_.tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(
        output_dir / "probabilities.npz",
        dev_cal_sample_ids=np.asarray(cal_sample_ids),
        dev_cal_y=y_cal,
        dev_cal_baseline_probs=np.asarray(cal_probs),
        dev_val_sample_ids=np.asarray(val_ids_ordered),
        dev_val_y=val_y,
        dev_val_baseline_probs=val_probs,
        dev_val_candidate_probs=candidate_val_probs,
    )
    print(json.dumps(report["dev_val"], indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--split-json", type=Path, required=True)
    parser.add_argument("--val-artifact-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--c-values", type=float, nargs="+", default=[0.001, 0.01, 0.1, 1.0, 10.0])
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("--threads must be positive.")
    import torch

    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    run_experiment(
        model_path=args.model_path,
        split_json=args.split_json,
        val_artifact_dir=args.val_artifact_dir,
        output_dir=args.output_dir,
        device=args.device,
        c_values=tuple(args.c_values),
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
