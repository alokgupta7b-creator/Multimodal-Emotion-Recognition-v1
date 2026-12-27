"""Accuracy-first speech experiment on dialogue-disjoint MELD train groups.

This is an isolated MFCC/statistical-feature baseline and class-weighted
candidate. It never reads MELD dev or test and never changes the app model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import librosa
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from project_config import MELD_MANIFESTS, MELD_PREPARED_ROOT, REPOSITORY_ROOT
from speech_emotion.audio_loader import load_audio
from speech_emotion.model.label_mapping import MELD_CLASS_NAMES
from speech_emotion.wav2vec2_model import load_meld_audio_records, preprocess_speech_waveform

SPLIT_COUNT = 5
SPLIT_SEED = 24117
BOOTSTRAP_SEED = 24118
BOOTSTRAP_REPLICATES = 1000
REGULARIZATION_GRID = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
CLASS_WEIGHT_POWERS = (0.15, 0.25, 0.5, 0.75, 1.0)
FEATURE_CONFIG = {
    "sample_rate": 16000,
    "app_waveform_preprocessing": "preprocess_speech_waveform(max_seconds=8, trim_silence=True)",
    "mfcc_count": 20,
    "mfcc_fft": 400,
    "hop_length": 160,
    "statistics": "mean_and_std_for_mfcc, delta_mfcc, rms, spectral_centroid, bandwidth, rolloff, zero_crossing_rate",
}


def _dialogue_id(sample_id: str) -> str:
    match = re.fullmatch(r"(?:train_)?(dia\d+)_utt\d+", sample_id)
    if match is None:
        raise ValueError(f"Unexpected MELD sample ID format: {sample_id!r}")
    return match.group(1)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _feature_vector(waveform: np.ndarray) -> np.ndarray:
    mfcc = librosa.feature.mfcc(
        y=waveform,
        sr=16000,
        n_mfcc=20,
        n_fft=400,
        hop_length=160,
    )
    delta_width = min(9, mfcc.shape[1] if mfcc.shape[1] % 2 else mfcc.shape[1] - 1)
    delta = (
        librosa.feature.delta(mfcc, order=1, width=delta_width)
        if delta_width >= 3
        else np.zeros_like(mfcc)
    )
    signals = (
        mfcc,
        delta,
        librosa.feature.rms(y=waveform, frame_length=400, hop_length=160),
        librosa.feature.spectral_centroid(y=waveform, sr=16000, n_fft=400, hop_length=160),
        librosa.feature.spectral_bandwidth(y=waveform, sr=16000, n_fft=400, hop_length=160),
        librosa.feature.spectral_rolloff(y=waveform, sr=16000, n_fft=400, hop_length=160),
        librosa.feature.zero_crossing_rate(y=waveform, frame_length=400, hop_length=160),
    )
    features = np.concatenate(
        [np.mean(signal, axis=1) for signal in signals]
        + [np.std(signal, axis=1) for signal in signals]
        + [np.asarray([np.log1p(len(waveform) / 16000.0)])]
    )
    if not np.isfinite(features).all():
        raise ValueError("Acoustic feature extraction produced non-finite values.")
    return features.astype(np.float32)


def _metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, Any]:
    label_ids = list(range(len(MELD_CLASS_NAMES)))
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, labels=label_ids, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, predictions, labels=label_ids, average="weighted", zero_division=0)),
        "per_class": classification_report(
            labels,
            predictions,
            labels=label_ids,
            target_names=list(MELD_CLASS_NAMES),
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=label_ids).tolist(),
    }


def _select_regularization(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    cal_features: np.ndarray,
    cal_labels: np.ndarray,
    *,
    class_weight_powers: tuple[float | None, ...],
) -> tuple[float, float | None, dict[int, float] | None, list[dict[str, Any]]]:
    trials = []
    train_counts = np.bincount(train_labels, minlength=len(MELD_CLASS_NAMES)).astype(np.float64)
    if np.any(train_counts == 0):
        raise ValueError("Training fold is missing a class required for class-weight selection.")
    for power in class_weight_powers:
        weights = None
        if power is not None:
            weights_array = np.power(train_counts.mean() / train_counts, power)
            weights_array /= np.average(weights_array, weights=train_counts)
            weights = {index: float(weight) for index, weight in enumerate(weights_array)}
        for c_value in REGULARIZATION_GRID:
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=c_value, class_weight=weights, max_iter=2000, random_state=SPLIT_SEED),
            )
            model.fit(train_features, train_labels)
            predictions = model.predict(cal_features)
            trials.append(
                {
                    "C": c_value,
                    "class_weight_power": power,
                    "accuracy": float(accuracy_score(cal_labels, predictions)),
                    "macro_f1": float(
                        f1_score(
                            cal_labels,
                            predictions,
                            labels=list(range(len(MELD_CLASS_NAMES))),
                            average="macro",
                            zero_division=0,
                        )
                    ),
                }
            )
    selected = max(
        trials,
        key=lambda row: (
            row["accuracy"],
            row["macro_f1"],
            -row["C"],
            -(row["class_weight_power"] or 0.0),
        ),
    )
    selected_power = selected["class_weight_power"]
    selected_weights = None
    if selected_power is not None:
        weights_array = np.power(train_counts.mean() / train_counts, selected_power)
        weights_array /= np.average(weights_array, weights=train_counts)
        selected_weights = {index: float(weight) for index, weight in enumerate(weights_array)}
    return float(selected["C"]), selected_power, selected_weights, trials


def _cluster_bootstrap(
    labels: np.ndarray,
    baseline_predictions: np.ndarray,
    candidate_predictions: np.ndarray,
    groups: np.ndarray,
) -> dict[str, Any]:
    by_group = {group: np.flatnonzero(groups == group) for group in np.unique(groups)}
    group_names = np.asarray(list(by_group))
    if len(group_names) < 2:
        raise ValueError("At least two held-out dialogues are required for cluster bootstrap intervals.")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    deltas: dict[str, list[float]] = {"accuracy": [], "macro_f1": [], "weighted_f1": []}
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled_groups = rng.choice(group_names, size=len(group_names), replace=True)
        indices = np.concatenate([by_group[group] for group in sampled_groups])
        base = _metrics(labels[indices], baseline_predictions[indices])
        cand = _metrics(labels[indices], candidate_predictions[indices])
        for metric in deltas:
            deltas[metric].append(cand[metric] - base[metric])
    return {
        "method": "paired dialogue-cluster bootstrap percentile interval",
        "replicates": BOOTSTRAP_REPLICATES,
        "seed": BOOTSTRAP_SEED,
        "candidate_minus_baseline_95pct_ci": {
            metric: [float(value) for value in np.percentile(values, [2.5, 97.5])]
            for metric, values in deltas.items()
        },
    }


def run_experiment(output_dir: Path) -> dict[str, Any]:
    manifest_path = MELD_MANIFESTS / "train_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"MELD train manifest not found: {manifest_path}")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite experiment output: {output_dir}")

    manifest = pd.read_csv(manifest_path)
    records = load_meld_audio_records("train", MELD_PREPARED_ROOT)
    record_by_id = {record["sample_id"]: record for record in records}
    missing_ids = sorted(set(manifest["sample_id"].astype(str)) - set(record_by_id))
    manifest_ids = set(manifest["sample_id"].astype(str))
    available = [record for record in records if record["sample_id"] in manifest_ids]
    sample_ids = np.asarray([str(record["sample_id"]) for record in available])
    labels = np.asarray([int(record["label"]) for record in available], dtype=np.int64)
    groups = np.asarray([_dialogue_id(sample_id) for sample_id in sample_ids])
    if len(np.unique(groups)) < SPLIT_COUNT:
        raise ValueError("Not enough distinct dialogue IDs for the configured grouped split.")

    splitter = StratifiedGroupKFold(n_splits=SPLIT_COUNT, shuffle=True, random_state=SPLIT_SEED)
    fold_by_index = np.full(len(sample_ids), -1, dtype=np.int64)
    for fold, (_, held_indices) in enumerate(splitter.split(np.zeros(len(labels)), labels, groups)):
        if np.any(fold_by_index[held_indices] != -1):
            raise RuntimeError("Dialogue split assigned an utterance to multiple folds.")
        fold_by_index[held_indices] = fold
    if np.any(fold_by_index < 0):
        raise RuntimeError("Dialogue split omitted utterances.")

    train_indices = np.flatnonzero((fold_by_index >= 2))
    cal_indices = np.flatnonzero(fold_by_index == 1)
    eval_indices = np.flatnonzero(fold_by_index == 0)
    train_groups = set(groups[train_indices])
    cal_groups = set(groups[cal_indices])
    eval_groups = set(groups[eval_indices])
    if train_groups & cal_groups or train_groups & eval_groups or cal_groups & eval_groups:
        raise RuntimeError("Train, calibration, and evaluation dialogues overlap.")
    if any(len(np.unique(labels[idx])) < len(MELD_CLASS_NAMES) for idx in (train_indices, cal_indices, eval_indices)):
        raise ValueError("At least one dialogue split lacks one or more emotion classes.")

    features = []
    started = time.perf_counter()
    for i, record in enumerate(available, start=1):
        waveform, metadata = load_audio(
            record["path"],
            target_sr=16000,
            mono=True,
            min_duration=0.05,
            max_duration=1000.0,
            silence_threshold_db=-200.0,
        )
        if not metadata.is_valid:
            raise ValueError(f"Invalid training audio {record['path']}: {metadata.status} ({metadata.reason})")
        waveform, _ = preprocess_speech_waveform(waveform, sample_rate=16000, max_seconds=8.0, trim_silence=True)
        features.append(_feature_vector(waveform))
        if i % 1000 == 0:
            print(f"Extracted {i}/{len(available)} train-audio feature vectors.", flush=True)
    feature_matrix = np.vstack(features)
    feature_extraction_seconds = time.perf_counter() - started

    baseline_c, _, _, baseline_selection = _select_regularization(
        feature_matrix[train_indices],
        labels[train_indices],
        feature_matrix[cal_indices],
        labels[cal_indices],
        class_weight_powers=(None,),
    )
    candidate_c, candidate_power, candidate_weights, candidate_selection = _select_regularization(
        feature_matrix[train_indices],
        labels[train_indices],
        feature_matrix[cal_indices],
        labels[cal_indices],
        class_weight_powers=CLASS_WEIGHT_POWERS,
    )
    baseline = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=baseline_c, class_weight=None, max_iter=2000, random_state=SPLIT_SEED),
    )
    candidate = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=candidate_c, class_weight=candidate_weights, max_iter=2000, random_state=SPLIT_SEED),
    )
    baseline.fit(feature_matrix[train_indices], labels[train_indices])
    candidate.fit(feature_matrix[train_indices], labels[train_indices])
    baseline_predictions = baseline.predict(feature_matrix[eval_indices])
    candidate_predictions = candidate.predict(feature_matrix[eval_indices])
    y_eval = labels[eval_indices]
    eval_group_ids = groups[eval_indices]
    heldout_dialogue_ids = sorted(set(eval_group_ids.tolist()))
    baseline_metrics = _metrics(y_eval, baseline_predictions)
    candidate_metrics = _metrics(y_eval, candidate_predictions)

    difference = {
        metric: candidate_metrics[metric] - baseline_metrics[metric]
        for metric in ("accuracy", "macro_f1", "weighted_f1")
    }
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "fresh MFCC/statistical-feature logistic baseline vs class-weighted candidate",
        "status": "exploratory_train_dialogue_holdout",
        "promotion": "not promoted; this is not the deployed inference model",
        "evaluation_independence": {
            "source_split": "MELD train only",
            "candidate_and_baseline_fitted_dialogues": len(train_groups),
            "selection_dialogues": len(cal_groups),
            "heldout_dialogues": len(heldout_dialogue_ids),
            "train_cal_eval_dialogue_overlap": False,
            "existing_deployed_checkpoint_comparison": "not made; deployed checkpoints were trained on MELD train and have seen these utterances",
            "meld_dev_or_test_read": False,
        },
        "data": {
            "manifest": str(manifest_path),
            "manifest_sha256": _sha256_file(manifest_path),
            "manifest_rows": int(len(manifest)),
            "audio_resolved_rows": int(len(available)),
            "missing_audio_count": len(missing_ids),
            "missing_audio_sample_ids": missing_ids,
            "class_order": list(MELD_CLASS_NAMES),
            "class_support_by_split": {
                name: {
                    label: int(np.sum(labels[indices] == label_id))
                    for label_id, label in enumerate(MELD_CLASS_NAMES)
                }
                for name, indices in (
                    ("train", train_indices),
                    ("selection", cal_indices),
                    ("heldout", eval_indices),
                )
            },
        },
        "split": {
            "method": "StratifiedGroupKFold, 5 folds; fold 0 held out, fold 1 selection, folds 2-4 fit",
            "seed": SPLIT_SEED,
            "train_sample_ids": sample_ids[train_indices].tolist(),
            "selection_sample_ids": sample_ids[cal_indices].tolist(),
            "heldout_sample_ids": sample_ids[eval_indices].tolist(),
            "train_dialogue_ids": sorted(train_groups),
            "selection_dialogue_ids": sorted(cal_groups),
            "heldout_dialogue_ids": heldout_dialogue_ids,
        },
        "feature_config": FEATURE_CONFIG,
        "feature_extraction_seconds": feature_extraction_seconds,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "librosa": librosa.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "selection": {
            "metric_priority": ["accuracy", "macro_f1"],
            "regularization_grid": list(REGULARIZATION_GRID),
            "candidate_class_weight_power_grid": list(CLASS_WEIGHT_POWERS),
            "baseline_selected_C": baseline_c,
            "candidate_selected_C": candidate_c,
            "candidate_selected_class_weight_power": candidate_power,
            "candidate_selected_class_weights": candidate_weights,
            "baseline_selection_trials": baseline_selection,
            "candidate_selection_trials": candidate_selection,
        },
        "heldout": {
            "sample_count": int(len(eval_indices)),
            "dialogue_count": len(heldout_dialogue_ids),
            "baseline": baseline_metrics,
            "candidate": candidate_metrics,
            "candidate_minus_baseline": difference,
            "paired_dialogue_cluster_bootstrap": _cluster_bootstrap(
                y_eval,
                baseline_predictions,
                candidate_predictions,
                eval_group_ids,
            ),
        },
        "decision": (
            "candidate_passes_accuracy_gate"
            if difference["accuracy"] >= 0.0
            else "candidate_rejected_accuracy_decreased"
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    joblib.dump(baseline, output_dir / "baseline.joblib")
    joblib.dump(candidate, output_dir / "candidate_class_weighted.joblib")
    np.savez_compressed(
        output_dir / "heldout_predictions.npz",
        sample_ids=sample_ids[eval_indices].astype(str),
        dialogue_ids=eval_group_ids.astype(str),
        labels=y_eval,
        baseline_predictions=baseline_predictions,
        candidate_predictions=candidate_predictions,
        baseline_probabilities=baseline.predict_proba(feature_matrix[eval_indices]),
        candidate_probabilities=candidate.predict_proba(feature_matrix[eval_indices]),
    )
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["heldout"], indent=2), flush=True)
    print(f"Decision: {report['decision']}; artifacts: {output_dir}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New, non-existing directory for model and reproducibility artifacts.",
    )
    args = parser.parse_args()
    output = args.output_dir if args.output_dir.is_absolute() else REPOSITORY_ROOT / args.output_dir
    run_experiment(output)


if __name__ == "__main__":
    main()
