"""Fresh, isolated dev_val validation of the deployed ResNet18/MTCNN video path."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from api.config import PRIMARY_RESNET_V2_SHA256
from facial_emotion.config import EMOTION_CLASSES
from facial_emotion.resnet_predictor import ResNetFacialEmotionPredictor
from project_config import MELD_ANNOTATIONS, MELD_MANIFESTS

_NO_FACE_PATTERN = re.compile(r"No detectable faces found across (\d+) sampled frames")
_FILTERED_FP_PATTERN = re.compile(r"filtered_fp=(\d+)")


def _sample_id(dialogue_id: str | int, utterance_id: str | int) -> str:
    return f"dev_dia{int(dialogue_id)}_utt{int(utterance_id)}"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    y = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.shape != (len(y), len(EMOTION_CLASSES)) or len(y) == 0:
        raise ValueError(f"Expected non-empty labels and an (N, {len(EMOTION_CLASSES)}) probability matrix.")
    if not np.isfinite(probs).all() or np.any(probs < 0.0):
        raise ValueError("Prediction probabilities must be finite and non-negative.")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("Each prediction probability row must sum to 1.")
    pred = probs.argmax(axis=1)
    labels_ordered = list(range(len(EMOTION_CLASSES)))
    names = list(EMOTION_CLASSES)
    report = classification_report(
        y,
        pred,
        labels=labels_ordered,
        target_names=names,
        output_dict=True,
        zero_division=0,
    )
    return {
        "samples": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=labels_ordered, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y, pred, labels=labels_ordered, average="weighted", zero_division=0)
        ),
        "class_counts": {name: int(np.sum(y == index)) for index, name in enumerate(names)},
        "predicted_counts": {name: int(np.sum(pred == index)) for index, name in enumerate(names)},
        "per_class": {
            name: {
                key: float(report[name][key])
                for key in ("precision", "recall", "f1-score", "support")
            }
            for name in names
        },
        "confusion_matrix": confusion_matrix(y, pred, labels=labels_ordered).tolist(),
    }


def _load_dev_splits(split_json: Path) -> tuple[set[str], set[str], dict[str, str], set[str]]:
    split = json.loads(split_json.read_text(encoding="utf-8"))
    cal_ids = set(split["cal_sample_ids"])
    val_ids = set(split["val_sample_ids"])
    annotations = _read_csv(MELD_ANNOTATIONS / "dev_sent_emo.csv")
    annotation_by_id: dict[str, str] = {}
    for row in annotations:
        sample_id = _sample_id(row["Dialogue_ID"], row["Utterance_ID"])
        if sample_id in annotation_by_id:
            raise ValueError(f"Duplicate dev annotation sample ID: {sample_id}")
        label = row["Emotion"].strip().lower()
        if label not in EMOTION_CLASSES:
            raise ValueError(f"Unknown MELD emotion {label!r} for {sample_id}.")
        annotation_by_id[sample_id] = label
    if not cal_ids or not val_ids or cal_ids & val_ids:
        raise ValueError("dev_cal and dev_val IDs must be non-empty and disjoint.")
    if not (cal_ids | val_ids) <= set(annotation_by_id):
        raise ValueError("dev_cal/dev_val split contains IDs absent from dev annotations.")

    dialogue_by_id = {
        _sample_id(row["Dialogue_ID"], row["Utterance_ID"]): str(row["Dialogue_ID"])
        for row in annotations
    }
    if {dialogue_by_id[sid] for sid in cal_ids} & {dialogue_by_id[sid] for sid in val_ids}:
        raise ValueError("dev_cal and dev_val overlap by dialogue.")
    return cal_ids, val_ids, annotation_by_id, set(annotation_by_id) - (cal_ids | val_ids)


def _crop_audit_wrapper(predictor: ResNetFacialEmotionPredictor) -> tuple[dict[str, Any], dict[str, str | None]]:
    audit: dict[str, Any] = {
        "crop_count": 0,
        "invalid_crop_count": 0,
        "crop_shapes": Counter(),
        "crop_dtypes": Counter(),
        "confidence_sum": 0.0,
        "confidence_count": 0,
        "sharpness_sum": 0.0,
        "brightness_sum": 0.0,
        "quality_count": 0,
    }
    current: dict[str, str | None] = {"sample_id": None}
    original_detect = predictor.detector.detect_frame

    def audited_detect(frame_bgr: np.ndarray, size: int | None = None, min_prob: float | None = None):
        detections, filtered = original_detect(frame_bgr, size=size, min_prob=min_prob)
        per_video = audit.setdefault("per_video", {})
        sid = current["sample_id"]
        if sid is not None:
            stats = per_video.setdefault(sid, {"detections": 0, "invalid_crops": 0, "filtered_false_positives": 0})
            stats["detections"] += len(detections)
            stats["filtered_false_positives"] += int(filtered)
        for detection in detections:
            shape = tuple(int(value) for value in detection.crop.shape)
            dtype = str(detection.crop.dtype)
            audit["crop_count"] += 1
            audit["crop_shapes"][str(shape)] += 1
            audit["crop_dtypes"][dtype] += 1
            audit["confidence_sum"] += float(detection.confidence)
            audit["confidence_count"] += 1
            audit["sharpness_sum"] += float(detection.sharpness)
            audit["brightness_sum"] += float(detection.brightness)
            audit["quality_count"] += 1
            if shape != (96, 96, 3) or detection.crop.dtype != np.uint8:
                audit["invalid_crop_count"] += 1
                if sid is not None:
                    per_video[sid]["invalid_crops"] += 1
        return detections, filtered

    predictor.detector.detect_frame = audited_detect
    return audit, current


def run_validation(
    *,
    model_path: Path,
    video_root: Path,
    split_json: Path,
    output_dir: Path,
    device: str = "cpu",
    expected_sha256: str = PRIMARY_RESNET_V2_SHA256,
) -> dict[str, Any]:
    """Validate mapped dev_val videos without fitting or changing model parameters."""
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing validation output: {output_dir}")
    model_path = Path(model_path)
    video_root = Path(video_root)
    if not model_path.is_file():
        raise FileNotFoundError(f"Facial checkpoint not found: {model_path}")
    if not video_root.is_dir():
        raise FileNotFoundError(f"Dev video directory not found: {video_root}")

    cal_ids, val_ids, annotation_labels, excluded_annotation_ids = _load_dev_splits(split_json)
    annotation_rows = _read_csv(MELD_ANNOTATIONS / "dev_sent_emo.csv")
    manifest_rows = _read_csv(MELD_MANIFESTS / "dev_manifest.csv")
    manifest_by_id = {row["sample_id"]: row for row in manifest_rows}
    if len(manifest_by_id) != len(manifest_rows):
        raise ValueError("Dev manifest contains duplicate sample IDs.")
    if set(manifest_by_id) != set(annotation_labels):
        raise ValueError("Dev manifest sample IDs do not match the annotation CSV.")

    annotation_by_id = {
        _sample_id(row["Dialogue_ID"], row["Utterance_ID"]): row for row in annotation_rows
    }
    filename_by_id: dict[str, str] = {}
    alignment_errors: list[dict[str, str]] = []
    for sample_id, row in annotation_by_id.items():
        manifest = manifest_by_id[sample_id]
        expected_name = f"dia{int(row['Dialogue_ID'])}_utt{int(row['Utterance_ID'])}.mp4"
        manifest_name = Path(manifest["video_path"]).name
        if manifest_name != expected_name:
            alignment_errors.append(
                {"sample_id": sample_id, "annotation_file": expected_name, "manifest_file": manifest_name}
            )
        if manifest["emotion"].strip().lower() != row["Emotion"].strip().lower():
            alignment_errors.append({"sample_id": sample_id, "annotation_label": row["Emotion"], "manifest_label": manifest["emotion"]})
        filename_by_id[sample_id] = expected_name
    if alignment_errors:
        raise ValueError(f"Annotation/manifest alignment failed for {len(alignment_errors)} rows.")

    media_files = sorted(
        path for path in video_root.iterdir() if path.is_file() and path.suffix.lower() == ".mp4"
    )
    media_counts = Counter(path.name for path in media_files)
    expected_names = set(filename_by_id.values())
    actual_names = set(media_counts)
    duplicate_names = sorted(name for name, count in media_counts.items() if count > 1)
    missing_names = sorted(expected_names - actual_names)
    extra_names = sorted(actual_names - expected_names)
    if duplicate_names:
        raise ValueError(f"Duplicate dev video basenames found: {duplicate_names}")
    files_by_name = {path.name: path for path in media_files}
    empty_matched_names = sorted(
        name for name in expected_names & actual_names if files_by_name[name].stat().st_size <= 0
    )
    mapping_records: list[dict[str, Any]] = []
    speaker_missing_ids: list[str] = []
    for sample_id, annotation in annotation_by_id.items():
        name = filename_by_id[sample_id]
        path = files_by_name.get(name)
        speaker = str(annotation.get("Speaker", "")).strip()
        if not speaker:
            speaker_missing_ids.append(sample_id)
        mapping_records.append(
            {
                "sample_id": sample_id,
                "dialogue_id": str(annotation["Dialogue_ID"]),
                "utterance_id": str(annotation["Utterance_ID"]),
                "speaker": speaker,
                "emotion": annotation["Emotion"].strip().lower(),
                "manifest_video_path": manifest_by_id[sample_id]["video_path"],
                "video_name": name,
                "split": "dev_cal" if sample_id in cal_ids else "dev_val" if sample_id in val_ids else "excluded",
                "video_exists": path is not None,
                "video_size_bytes": int(path.stat().st_size) if path is not None else None,
            }
        )

    val_entries: list[dict[str, Any]] = []
    missing_val: list[str] = []
    for sample_id in sorted(val_ids):
        annotation = annotation_by_id[sample_id]
        name = filename_by_id[sample_id]
        path = files_by_name.get(name)
        if path is None:
            missing_val.append(sample_id)
            continue
        if path.stat().st_size <= 0:
            raise ValueError(f"Mapped dev_val video is empty: {path}")
        val_entries.append(
            {
                "sample_id": sample_id,
                "dialogue_id": str(annotation["Dialogue_ID"]),
                "utterance_id": str(annotation["Utterance_ID"]),
                "speaker": str(annotation.get("Speaker", "")),
                "label": annotation_labels[sample_id],
                "label_index": EMOTION_CLASSES.index(annotation_labels[sample_id]),
                "video_name": name,
                "video_path": path,
                "video_size_bytes": int(path.stat().st_size),
            }
        )

    predictor = ResNetFacialEmotionPredictor(
        model_path=model_path,
        expected_sha256=expected_sha256,
        fallback_model_path=None,
        fallback_expected_sha256=None,
        device=device,
        strict_fp32=True,
        default_pooling="raw_all_detections_mean_prob",
        n_sample_frames=8,
        use_calibration=True,
    )
    crop_audit, current = _crop_audit_wrapper(predictor)
    records: list[dict[str, Any]] = []
    probabilities: list[list[float]] = []
    labels: list[int] = []
    sample_ids: list[str] = []
    failures: list[dict[str, str]] = []
    frame_totals = Counter()
    started = time.perf_counter()

    for index, entry in enumerate(val_entries, start=1):
        current["sample_id"] = entry["sample_id"]
        try:
            result = predictor.predict_video(
                entry["video_path"],
                n_sample_frames=8,
                pooling="raw_all_detections_mean_prob",
                max_video_seconds=60.0,
                use_sequential_grab=True,
            )
        except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
            message = str(exc)
            no_face_match = _NO_FACE_PATTERN.search(message)
            failure_type = "no_face_detected" if no_face_match else "video_processing_error"
            sampled_frames = int(no_face_match.group(1)) if no_face_match else 0
            if sampled_frames:
                frame_totals["sampled"] += sampled_frames
            filtered_match = _FILTERED_FP_PATTERN.search(message)
            if filtered_match:
                frame_totals["filtered_false_positives"] += int(filtered_match.group(1))
            failures.append(
                {
                    "sample_id": entry["sample_id"],
                    "video_name": entry["video_name"],
                    "speaker": entry["speaker"],
                    "label": entry["label"],
                    "failure_type": failure_type,
                    "reason": message,
                }
            )
            records.append({**{k: v for k, v in entry.items() if k != "video_path"}, "status": failure_type, "sampled_frames": sampled_frames, "error": message})
        else:
            probs = [float(result["probabilities"][name]) for name in EMOTION_CLASSES]
            probabilities.append(probs)
            labels.append(int(entry["label_index"]))
            sample_ids.append(entry["sample_id"])
            accounting = result["frame_accounting"]
            frame_totals["sampled"] += int(accounting["frames_sampled"])
            frame_totals["decoded"] += int(accounting["frames_decoded"])
            frame_totals["with_faces"] += int(accounting["frames_with_detected_faces"])
            frame_totals["multi_face"] += int(accounting["multi_face_frames"])
            frame_totals["detections"] += int(accounting["total_face_detections"])
            frame_totals["filtered_false_positives"] += int(accounting["false_positives_filtered"])
            frame_totals["unique_tracks"] += int(accounting["unique_tracks"])
            records.append(
                {
                    **{k: v for k, v in entry.items() if k != "video_path"},
                    "status": "predicted",
                    "prediction": result,
                }
            )
        if index % 25 == 0 or index == len(val_entries):
            print(f"dev_val videos processed: {index}/{len(val_entries)}", flush=True)

    if not probabilities:
        raise RuntimeError("No dev_val videos produced a face prediction.")
    y = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=np.float64)
    metrics = _metrics(y, probs)
    successful_by_class = {
        name: int(np.sum(y == class_index)) for class_index, name in enumerate(EMOTION_CLASSES)
    }
    expected_by_class = {
        name: sum(annotation_labels[sid] == name for sid in val_ids)
        for name in EMOTION_CLASSES
    }
    crop_audit_summary = {
        "crop_count": int(crop_audit["crop_count"]),
        "invalid_crop_count": int(crop_audit["invalid_crop_count"]),
        "crop_shapes": dict(crop_audit["crop_shapes"]),
        "crop_dtypes": dict(crop_audit["crop_dtypes"]),
        "videos_with_crops": len(crop_audit.get("per_video", {})),
        "mean_detection_confidence": (
            float(crop_audit["confidence_sum"] / crop_audit["confidence_count"])
            if crop_audit["confidence_count"]
            else None
        ),
        "mean_sharpness": (
            float(crop_audit["sharpness_sum"] / crop_audit["quality_count"])
            if crop_audit["quality_count"]
            else None
        ),
        "mean_brightness": (
            float(crop_audit["brightness_sum"] / crop_audit["quality_count"])
            if crop_audit["quality_count"]
            else None
        ),
    }
    metadata_path = model_path.parent / "training_metadata.json"
    calibration_path = model_path.parent / "calibration.json"
    training_metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    calibration_metadata = json.loads(calibration_path.read_text(encoding="utf-8")) if calibration_path.is_file() else {}
    report = {
        "experiment": "fresh_dev_val_facial_expression_validation",
        "evaluation_split": "dev_val",
        "selection_or_tuning_on_dev_val": False,
        "classes": list(EMOTION_CLASSES),
        "model": {
            "identifier": predictor.model_identifier,
            "active_role": predictor.active_role,
            "checkpoint_path": str(predictor.path.resolve()),
            "checkpoint_sha256": predictor.checkpoint_sha256,
            "expected_sha256": expected_sha256,
            "architecture": predictor.architecture,
            "calibrated": predictor.calibration is not None,
            "calibration_method": predictor.calibration.method if predictor.calibration is not None else None,
            "calibration_fit_split": calibration_metadata.get("fit_split"),
            "training_selected_variant": training_metadata.get("selected_variant"),
            "training_best_epoch": training_metadata.get("best_epoch"),
        },
        "split_independence": {
            "dev_cal_ids": len(cal_ids),
            "dev_val_ids": len(val_ids),
            "dev_annotations_excluded_from_audio_split": sorted(excluded_annotation_ids),
            "sample_id_overlap": len(cal_ids & val_ids),
            "dialogue_id_overlap": 0,
            "selection_and_calibration_split": "dev_cal",
        },
        "mapping": {
            "annotation_rows": len(annotation_by_id),
            "manifest_rows": len(manifest_by_id),
            "video_files": len(media_files),
            "matched_annotation_video_ids": len(expected_names & actual_names),
            "missing_video_names": missing_names,
            "extra_video_names": extra_names,
            "empty_matched_video_names": empty_matched_names,
            "speaker_annotation_missing_ids": sorted(speaker_missing_ids),
            "annotation_manifest_alignment_errors": alignment_errors,
            "dev_val_ids": len(val_ids),
            "dev_val_mapped_videos": len(val_entries),
            "dev_val_missing_video_ids": missing_val,
        },
        "coverage": {
            "dev_val_annotations": len(val_ids),
            "mapped_nonempty_dev_val_videos": len(val_entries),
            "predicted_videos": int(len(y)),
            "no_face_videos": sum(item["failure_type"] == "no_face_detected" for item in failures),
            "processing_failures": sum(item["failure_type"] == "video_processing_error" for item in failures),
            "missing_video_ids": len(missing_val),
            "video_prediction_rate_over_annotations": float(len(y) / len(val_ids)),
            "videos_with_faces_over_mapped_videos": float(
                len(y) / max(1, len(val_entries))
            ),
            "sampled_frames": int(frame_totals["sampled"]),
            "frames_decoded": int(frame_totals["decoded"]),
            "sampled_frames_with_faces": int(frame_totals["with_faces"]),
            "frame_face_detection_rate": float(
                frame_totals["with_faces"] / max(1, frame_totals["sampled"])
            ),
            "face_detections": int(frame_totals["detections"]),
            "multi_face_frames": int(frame_totals["multi_face"]),
            "filtered_false_positives": int(frame_totals["filtered_false_positives"]),
            "unique_tracks": int(frame_totals["unique_tracks"]),
            "successful_predictions_by_class": successful_by_class,
            "dev_val_support_by_class_before_video_failures": expected_by_class,
        },
        "crop_audit": crop_audit_summary,
        "metrics_on_face_predictions": metrics,
        "video_failures": failures,
        "inference_seconds": float(time.perf_counter() - started),
    }

    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (output_dir / "dataset_mapping.jsonl").open("w", encoding="utf-8") as handle:
        for record in mapping_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    with (output_dir / "video_predictions.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    np.savez_compressed(
        output_dir / "probabilities.npz",
        sample_ids=np.asarray(sample_ids),
        y_true=y,
        probabilities=probs,
    )
    print(json.dumps({"coverage": report["coverage"], "metrics": metrics}, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True, help="Path to dev_splits_complete.")
    parser.add_argument("--split-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Must be a new location.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--expected-sha256", default=PRIMARY_RESNET_V2_SHA256)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("--threads must be positive.")
    import torch

    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    run_validation(
        model_path=args.model_path,
        video_root=args.video_root,
        split_json=args.split_json,
        output_dir=args.output_dir,
        device=args.device,
        expected_sha256=args.expected_sha256,
    )


if __name__ == "__main__":
    main()
