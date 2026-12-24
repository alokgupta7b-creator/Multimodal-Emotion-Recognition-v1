import csv
import json
from pathlib import Path
import numpy as np

root = Path("models/facial_experiments/mtcnn_candidate_cache/train")
output = root / "training_selection_manifest.csv"

if output.exists():
    raise FileExistsError(f"Will not overwrite existing file: {output}")

rows = []

for path in sorted(root.glob("*.npz")):
    if path.stem == "training_selection_manifest":
        continue

    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        tracks = meta.get("tracks", [])
        track_details = []
        qualifying_ids = []

        for track in tracks:
            items = track.get("items", [])

            if not items:
                continue

            coverage = len(items)
            median_sharpness = float(np.median(
                [x["sharpness"] for x in items]
            ))
            median_area = float(np.median(
                [x["area"] for x in items]
            ))
            mean_confidence = float(np.mean(
                [x["confidence"] for x in items]
            ))
            median_brightness = float(np.median(
                [x["brightness"] for x in items]
            ))

            passed = (
                coverage >= 3
                and median_sharpness >= 75
                and median_area >= 5000
                and mean_confidence >= 0.90
            )

            if passed:
                qualifying_ids.append(track["track_id"])

            track_details.append({
                "track_id": track["track_id"],
                "coverage": coverage,
                "median_sharpness": round(median_sharpness, 2),
                "median_area": round(median_area, 2),
                "mean_confidence": round(mean_confidence, 4),
                "median_brightness": round(median_brightness, 2),
                "quality_pass": passed,
                "frame_indexes": [
                    x.get("video_frame_index") for x in items
                ],
                "crop_indexes": [
                    x.get("crop_index") for x in items
                ]
            })

        if len(qualifying_ids) == 1:
            category = "SINGLE_TRACK_CANDIDATE"
        elif len(qualifying_ids) > 1:
            category = "AMBIGUOUS_MULTIPLE_TRACKS"
        else:
            category = "NO_QUALIFYING_TRACK"

        rows.append({
            "sample_id": path.stem,
            "emotion": meta.get("emotion", ""),
            "track_count": len(tracks),
            "qualifying_track_count": len(qualifying_ids),
            "qualifying_track_ids": json.dumps(qualifying_ids),
            "category": category,
            "speaker_identity_verified": False,
            "track_details": json.dumps(track_details)
        })

fields = [
    "sample_id",
    "emotion",
    "track_count",
    "qualifying_track_count",
    "qualifying_track_ids",
    "category",
    "speaker_identity_verified",
    "track_details"
]

with output.open("x", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print("MANIFEST CREATED")
print("=" * 55)
print("Videos:", len(rows))
print("Single-track candidates:",
      sum(r["category"] == "SINGLE_TRACK_CANDIDATE" for r in rows))
print("Multiple-track ambiguous:",
      sum(r["category"] == "AMBIGUOUS_MULTIPLE_TRACKS" for r in rows))
print("No qualifying track:",
      sum(r["category"] == "NO_QUALIFYING_TRACK" for r in rows))
print("Speaker identity verified: 0")
print("Saved:", output.resolve())
