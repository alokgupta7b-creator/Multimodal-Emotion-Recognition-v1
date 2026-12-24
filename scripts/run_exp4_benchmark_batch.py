import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN

import scripts.run_exp4_face_detection as exp4
from scripts.phase17b_common import (
    IMAGE_SIZE,
    align_face_robust,
    assert_no_test_path,
    assert_valid_split,
    crop_unaligned_square,
    load_video_manifest,
)
from facial_emotion.detector import open_video_capture


SEED = 42
N_VIDEOS = 50


def read_and_validate_batch(batch_csv, manifest_rows):
    """Load exactly 50 unique training videos and validate their labels."""

    manifest_by_id = {
        row["sample_id"]: row for row in manifest_rows
    }

    selected = []
    seen = set()

    with Path(batch_csv).open(
        "r", newline="", encoding="utf-8-sig"
    ) as f:
        reader = csv.DictReader(f)

        required = {"sample_id", "emotion"}
        if not required.issubset(reader.fieldnames or []):
            raise RuntimeError(
                "Batch CSV must contain sample_id and emotion columns."
            )

        for item in reader:
            sample_id = item["sample_id"].strip()
            emotion = item["emotion"].strip()

            if not sample_id:
                raise RuntimeError("Empty sample_id in batch CSV.")

            if sample_id in seen:
                raise RuntimeError(
                    f"Duplicate sample ID: {sample_id}"
                )
            seen.add(sample_id)

            if sample_id not in manifest_by_id:
                raise RuntimeError(
                    f"Sample is not in the training manifest: {sample_id}"
                )

            row = manifest_by_id[sample_id]

            if emotion != row["emotion"]:
                raise RuntimeError(
                    f"Emotion mismatch for {sample_id}: "
                    f"CSV={emotion}, manifest={row['emotion']}"
                )

            assert_no_test_path(row["video_path"])
            selected.append(row)

    if len(selected) != N_VIDEOS:
        raise RuntimeError(
            f"Expected exactly {N_VIDEOS} videos, "
            f"but found {len(selected)}."
        )

    return selected


def main():
    parser = argparse.ArgumentParser(
        description="Run the Exp4 MTCNN benchmark on one 50-video batch."
    )
    parser.add_argument(
        "--batch-csv",
        required=True,
        help="Path to batch1_50.csv or batch2_50.csv",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="New output directory for this batch",
    )
    args = parser.parse_args()

    batch_csv = Path(args.batch_csv)
    out_dir = Path(args.out_dir)

    if not batch_csv.is_file():
        raise SystemExit(f"Batch CSV not found: {batch_csv}")

    if out_dir.exists():
        raise SystemExit(
            f"STOP: Output directory already exists: {out_dir}\n"
            "Inspect it. Do not overwrite existing results."
        )

    assert_valid_split("train")

    print("=" * 65)
    print("MTCNN 50-VIDEO REPRESENTATIVE BENCHMARK")
    print("=" * 65)
    print("Batch CSV:", batch_csv)
    print("Output:", out_dir)

    # Load training rows only. Never load the test split.
    manifest_rows = load_video_manifest("train")

    selected = read_and_validate_batch(
        batch_csv, manifest_rows
    )

    groups = {}
    for row in selected:
        groups.setdefault(row["emotion"], []).append(row)

    if len(groups) != 7:
        raise RuntimeError(
            f"Expected 7 emotion classes, found {len(groups)}."
        )

    print("\nValidated videos:", len(selected))
    print("Emotion distribution:")
    print(dict(sorted(Counter(
        row["emotion"] for row in selected
    ).items())))

    # Create output only after all input validation passes.
    out_dir.mkdir(parents=True)

    # Preserve the exact input selection used for this run.
    with (out_dir / "selected_videos.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=["sample_id", "emotion"]
        )
        writer.writeheader()
        writer.writerows(
            {
                "sample_id": row["sample_id"],
                "emotion": row["emotion"],
            }
            for row in selected
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nDevice:", device)
    print("PyTorch:", torch.__version__)
    print("Seed:", SEED)

    # Same MTCNN configuration as the original Exp4 benchmark.
    mtcnn = MTCNN(
        keep_all=True,
        min_face_size=24,
        thresholds=[0.6, 0.7, 0.7],
        factor=0.709,
        device=device,
    )

    records = []
    unaligned_crops = []
    aligned_crops = []
    sample_ids = []
    labels = []

    total_start = time.perf_counter()

    for idx, row in enumerate(selected, start=1):
        video_start = time.perf_counter()

        record = {
            "sample_id": row["sample_id"],
            "emotion": row["emotion"],
            "status": "failed",
            "detection_success": False,
            "alignment_success": False,
            "confidence": None,
            "face_width": None,
            "face_height": None,
            "face_area": None,
            "yaw_asym": None,
            "roll_deg": None,
            "frame_idx": None,
            "frames_tested": 0,
            "native_fallback_used": False,
            "error": "",
        }

        cap = None

        try:
            video_path = assert_no_test_path(
                row["video_path"]
            )
            cap = open_video_capture(video_path)

            if not cap.isOpened():
                record["error"] = "video_open_failed"

            else:
                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                ) or 0

                chosen_det = None
                chosen_frame = None
                chosen_fidx = -1

                if total_frames > 0:
                    fractions = [
                        0.50, 0.25, 0.75, 0.12, 0.88
                    ]
                    candidate_indices = []
                    seen_indices = set()

                    for fraction in fractions:
                        fi = int(np.clip(
                            round(
                                fraction * (total_frames - 1)
                            ),
                            0,
                            total_frames - 1,
                        ))

                        if fi not in seen_indices:
                            seen_indices.add(fi)
                            candidate_indices.append(fi)

                    for fi in candidate_indices:
                        cap.set(
                            cv2.CAP_PROP_POS_FRAMES, fi
                        )
                        ok, frame = cap.read()

                        if not ok or frame is None:
                            continue

                        record["frames_tested"] += 1

                        detections = exp4._detect_mtcnn_scaled(
                            mtcnn,
                            frame,
                            target_width=640,
                            min_prob=0.90,
                        )

                        if not detections:
                            record["native_fallback_used"] = True
                            detections = exp4._detect_mtcnn_scaled(
                                mtcnn,
                                frame,
                                target_width=None,
                                min_prob=0.90,
                            )

                        if detections:
                            chosen_det = (
                                exp4._select_salient_face(
                                    detections, frame.shape
                                )
                            )
                            chosen_frame = frame
                            chosen_fidx = fi
                            break

                else:
                    # Same sequential fallback policy as Exp4.
                    fi = 0

                    while True:
                        ok, frame = cap.read()

                        if not ok or frame is None:
                            break

                        if fi % 8 == 0:
                            record["frames_tested"] += 1

                            detections = (
                                exp4._detect_mtcnn_scaled(
                                    mtcnn,
                                    frame,
                                    target_width=640,
                                    min_prob=0.90,
                                )
                            )

                            if not detections:
                                record["native_fallback_used"] = True
                                detections = (
                                    exp4._detect_mtcnn_scaled(
                                        mtcnn,
                                        frame,
                                        target_width=None,
                                        min_prob=0.90,
                                    )
                                )

                            if detections:
                                chosen_det = (
                                    exp4._select_salient_face(
                                        detections, frame.shape
                                    )
                                )
                                chosen_frame = frame
                                chosen_fidx = fi
                                break

                        fi += 1

                if chosen_det is None or chosen_frame is None:
                    record["error"] = "no_face_detected"

                else:
                    record["detection_success"] = True
                    record["confidence"] = float(
                        chosen_det["prob"]
                    )
                    record["face_width"] = float(
                        chosen_det["bbox_xyxy"][2]
                        - chosen_det["bbox_xyxy"][0]
                    )
                    record["face_height"] = float(
                        chosen_det["bbox_xyxy"][3]
                        - chosen_det["bbox_xyxy"][1]
                    )
                    record["face_area"] = float(
                        chosen_det["area"]
                    )
                    record["yaw_asym"] = float(
                        chosen_det["yaw_asym"]
                    )
                    record["frame_idx"] = chosen_fidx

                    crop_u = crop_unaligned_square(
                        chosen_frame,
                        chosen_det["bbox_xyxy"],
                        size=IMAGE_SIZE,
                        margin=0.08,
                    )

                    if chosen_det["landmarks"] is not None:
                        crop_a, align_meta = align_face_robust(
                            chosen_frame,
                            chosen_det["bbox_xyxy"],
                            chosen_det["landmarks"],
                            size=IMAGE_SIZE,
                        )
                    else:
                        crop_a = None
                        align_meta = {"valid": False}

                    if (
                        crop_a is not None
                        and align_meta.get("valid")
                    ):
                        record["alignment_success"] = True
                        record["roll_deg"] = float(
                            align_meta["roll_deg"]
                        )

                    if crop_u is None:
                        record["error"] = (
                            "unaligned_crop_failed"
                        )
                    elif not record["alignment_success"]:
                        record["error"] = "alignment_failed"
                    else:
                        record["status"] = "success"

                    if crop_u is not None and crop_a is not None:
                        sample_ids.append(row["sample_id"])
                        labels.append(int(row["label"]))
                        unaligned_crops.append(crop_u)
                        aligned_crops.append(crop_a)

        except Exception as exc:
            record["error"] = (
                f"{type(exc).__name__}: {str(exc)[:250]}"
            )

        finally:
            if cap is not None:
                cap.release()

        # Record elapsed time even for failed videos.
        record["elapsed_seconds"] = round(
            time.perf_counter() - video_start, 3
        )
        records.append(record)

        print(
            f"[{idx:03d}/{N_VIDEOS}] "
            f"{row['emotion']:<9} "
            f"| detection={record['detection_success']} "
            f"| alignment={record['alignment_success']} "
            f"| {record['elapsed_seconds']:.2f}s"
        )

    # Save detailed per-video results.
    elapsed = time.perf_counter() - total_start

    with (out_dir / "benchmark_results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(records[0].keys())
        )
        writer.writeheader()
        writer.writerows(records)

    # Save crops if at least one video produced both crops.
    if unaligned_crops:
        np.savez_compressed(
            out_dir / "benchmark_crops.npz",
            sample_ids=np.asarray(sample_ids),
            labels=np.asarray(labels, dtype=np.int64),
            unaligned=np.stack(
                unaligned_crops
            ).astype(np.uint8),
            aligned=np.stack(
                aligned_crops
            ).astype(np.uint8),
        )

    detected = sum(
        r["detection_success"] for r in records
    )
    aligned = sum(
        r["alignment_success"] for r in records
    )
    fully_successful = sum(
        r["status"] == "success" for r in records
    )

    emotion_summary = {}

    for emotion in sorted(groups):
        subset = [
            r for r in records
            if r["emotion"] == emotion
        ]

        emotion_summary[emotion] = {
            "total": len(subset),
            "detected": sum(
                r["detection_success"] for r in subset
            ),
            "aligned": sum(
                r["alignment_success"] for r in subset
            ),
            "fully_successful": sum(
                r["status"] == "success" for r in subset
            ),
        }

    confidences = [
        r["confidence"] for r in records
        if r["confidence"] is not None
    ]
    times = [
        r["elapsed_seconds"] for r in records
    ]

    summary = {
        "split": "train",
        "seed": SEED,
        "device": str(device),
        "requested_videos": N_VIDEOS,
        "detected_videos": detected,
        "aligned_videos": aligned,
        "fully_successful_videos": fully_successful,
        "detection_rate": detected / N_VIDEOS,
        "alignment_rate_of_detected": (
            aligned / detected if detected else 0
        ),
        "overall_success_rate": (
            fully_successful / N_VIDEOS
        ),
        "mean_confidence": (
            float(np.mean(confidences))
            if confidences else None
        ),
        "median_confidence": (
            float(np.median(confidences))
            if confidences else None
        ),
        "mean_seconds_per_video": (
            float(np.mean(times)) if times else None
        ),
        "total_elapsed_seconds": round(elapsed, 2),
        "emotion_summary": emotion_summary,
        "error_counts": dict(Counter(
            r["error"] for r in records if r["error"]
        )),
    }

    (out_dir / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("BATCH BENCHMARK COMPLETE")
    print("=" * 65)
    print("Videos:", N_VIDEOS)
    print("Detected:", detected)
    print("Aligned:", aligned)
    print("Fully successful:", fully_successful)
    print(
        "Detection rate:",
        f"{100 * detected / N_VIDEOS:.1f}%"
    )
    print(
        "Alignment rate among detected:",
        f"{100 * aligned / detected:.1f}%"
        if detected else "N/A"
    )
    print(
        "Overall success rate:",
        f"{100 * fully_successful / N_VIDEOS:.1f}%"
    )
    print("Mean confidence:", summary["mean_confidence"])
    print(
        "Mean seconds/video:",
        summary["mean_seconds_per_video"]
    )
    print("Total time:", round(elapsed, 2), "seconds")

    print("\nEmotion-wise results:")
    for emotion, values in emotion_summary.items():
        print(emotion, values)

    print("\nError counts:", summary["error_counts"])
    print("Results folder:", out_dir.resolve())

    del mtcnn

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()