from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import pandas as pd

from project_config import MELD_MANIFESTS, MELD_ANNOTATIONS, MELD_MEDIA_ROOT
from facial_emotion.mtcnn_detector import (
    MtcnnFaceDetector,
    bbox_iou_xywh,
    normalized_center_distance_xywh,
)


def associate_all_tracks(frame_detections, frame_w, frame_h):
    """Associate detections while preserving every candidate track."""
    tracks = []
    next_track_id = 0

    for frame_idx, detections in enumerate(frame_detections):
        candidates = []

        for track_idx, track in enumerate(tracks):
            if frame_idx - track["last_frame"] > 3:
                continue

            for det_idx, det in enumerate(detections):
                iou = bbox_iou_xywh(
                    track["last_bbox"], det.bbox_xywh
                )
                distance = normalized_center_distance_xywh(
                    track["last_bbox"], det.bbox_xywh,
                    frame_w, frame_h
                )

                if iou >= 0.08 or distance <= 0.28:
                    score = iou + max(
                        0.0, 1.0 - distance / 0.28
                    ) * 0.5
                    candidates.append((score, track_idx, det_idx))

        candidates.sort(reverse=True)

        used_tracks = set()
        used_detections = set()

        for _, track_idx, det_idx in candidates:
            if track_idx in used_tracks or det_idx in used_detections:
                continue

            det = detections[det_idx]
            track = tracks[track_idx]

            track["items"].append((frame_idx, det_idx, det))
            track["last_frame"] = frame_idx
            track["last_bbox"] = det.bbox_xywh

            used_tracks.add(track_idx)
            used_detections.add(det_idx)

        for det_idx, det in enumerate(detections):
            if det_idx not in used_detections:
                tracks.append({
                    "track_id": next_track_id,
                    "items": [(frame_idx, det_idx, det)],
                    "last_frame": frame_idx,
                    "last_bbox": det.bbox_xywh,
                })
                next_track_id += 1

    return tracks


def process_video(row, annotation, detector, output_path):
    video_path = (MELD_MEDIA_ROOT / str(row["video_path"])).resolve()

    if not video_path.is_file():
        raise FileNotFoundError(str(video_path))

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("Could not open video")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))

        if total_frames <= 0:
            raise RuntimeError("Invalid video frame count")

        frame_indices = sorted(set(
            round(i * (total_frames - 1) / 3)
            for i in range(4)
        ))

        all_detections = []
        frame_w = 0
        frame_h = 0
        frame_records = []

        for frame_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()

            if not ok:
                all_detections.append([])
                frame_records.append({
                    "frame_index": frame_idx,
                    "read_ok": False,
                    "detections": 0,
                })
                continue

            frame_h, frame_w = frame.shape[:2]
            detections, filtered = detector.detect_frame(
                frame, size=96
            )

            all_detections.append(detections)
            frame_records.append({
                "frame_index": frame_idx,
                "timestamp_sec": (
                    frame_idx / fps if fps > 0 else None
                ),
                "read_ok": True,
                "detections": len(detections),
                "rejected_detections": filtered,
            })

    finally:
        cap.release()

    tracks = associate_all_tracks(
        all_detections, frame_w, frame_h
    )

    crops = []
    detection_records = []
    track_records = []

    for track in tracks:
        track_items = []

        for frame_idx, det_idx, det in track["items"]:
            crop_index = len(crops)
            crops.append(det.crop)

            record = {
                "crop_index": crop_index,
                "track_id": track["track_id"],
                "sampled_frame_index": frame_idx,
                "video_frame_index": frame_indices[frame_idx],
                "detection_index": det_idx,
                "bbox_xywh": list(det.bbox_xywh),
                "bbox_xyxy": list(det.bbox_xyxy),
                "confidence": det.confidence,
                "area": det.area,
                "sharpness": det.sharpness,
                "brightness": det.brightness,
            }

            detection_records.append(record)
            track_items.append(record)

        track_records.append({
            "track_id": track["track_id"],
            "frames_detected": len(track_items),
            "mean_confidence": float(np.mean([
                item["confidence"] for item in track_items
            ])),
            "mean_area": float(np.mean([
                item["area"] for item in track_items
            ])),
            "mean_sharpness": float(np.mean([
                item["sharpness"] for item in track_items
            ])),
            "items": track_items,
        })

    if crops:
        crop_array = np.stack(crops).astype(np.uint8)
    else:
        crop_array = np.empty((0, 96, 96, 3), dtype=np.uint8)

    payload = {
        "sample_id": str(row["sample_id"]),
        "split": "train",
        "speaker_annotation": str(annotation["Speaker"]),
        "emotion": str(annotation["Emotion"]).lower(),
        "total_video_frames": total_frames,
        "fps": fps,
        "sampled_frame_indices": frame_indices,
        "frame_records": frame_records,
        "detection_count": len(detection_records),
        "track_count": len(track_records),
        "tracks": track_records,
        "speaker_identity_verified": False,
        "selection_policy": "Preserve all candidate tracks; no automatic speaker assignment",
    }

    temporary_path = output_path.with_name(
        output_path.stem + ".tmp.npz"
    )

    np.savez_compressed(
        temporary_path,
        crops=crop_array,
        metadata=np.asarray(json.dumps(payload)),
    )

    os.replace(temporary_path, output_path)

    return len(detection_records), len(track_records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--selection", type=str, default=None)
    args = parser.parse_args()

    if args.limit < 1:
        raise ValueError("--limit must be at least 1")

    output_dir = (
        Path("models") / "facial_experiments" /
        "mtcnn_candidate_cache" / "train"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(
        MELD_MANIFESTS / "train_manifest.csv"
    )
    annotations = pd.read_csv(
        MELD_ANNOTATIONS / "train_sent_emo.csv"
    )

    merged = manifest.merge(
        annotations[
            ["Dialogue_ID", "Utterance_ID", "Speaker", "Emotion"]
        ],
        left_on=["dialogue_id", "utterance_id"],
        right_on=["Dialogue_ID", "Utterance_ID"],
        how="left",
        validate="one_to_one",
    )

    merged = merged[
        merged["video_status"].eq("ok")
        & merged["Speaker"].notna()
    ]

    if args.selection:
        selection = pd.read_csv(args.selection)
        selected_ids = set(selection["sample_id"].astype(str))

        merged = merged[
            merged["sample_id"].astype(str).isin(selected_ids)
        ]

        if len(merged) != len(selected_ids):
            raise ValueError(
                "Some selected sample IDs are missing or invalid."
            )
    else:
        merged = merged.head(args.limit)

    detector = MtcnnFaceDetector(
        device="cpu",
        min_prob=0.90,
    )

    print("MTCNN CANDIDATE CACHE")
    print("Split: TRAIN ONLY")
    print("Videos requested:", len(merged))
    print("Output:", output_dir.resolve())
    print("=" * 55)

    for _, row in merged.iterrows():
        sample_id = str(row["sample_id"])
        output_path = output_dir / f"{sample_id}.npz"

        if output_path.exists():
            print("SKIP (already cached):", sample_id)
            continue

        try:
            detection_count, track_count = process_video(
                row, row, detector, output_path
            )

            print(
                f"SUCCESS: {sample_id} | "
                f"detections={detection_count} | "
                f"tracks={track_count}"
            )

        except Exception as exc:
            print(f"ERROR: {sample_id}: {exc}")

    print("=" * 55)
    print("Diagnostic cache batch complete.")
    print("No test videos were accessed.")


if __name__ == "__main__":
    main()
