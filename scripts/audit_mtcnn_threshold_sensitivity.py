import json
from pathlib import Path
import numpy as np

root = Path("models/facial_experiments/mtcnn_candidate_cache/train")
tracks = []

for path in sorted(root.glob("*.npz")):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())

        for track in meta.get("tracks", []):
            items = track.get("items", [])
            if not items:
                continue

            tracks.append({
                "video": path.stem,
                "track": track["track_id"],
                "coverage": len(items),
                "area": np.median([x["area"] for x in items]),
                "sharpness": np.median([x["sharpness"] for x in items]),
                "confidence": np.mean([x["confidence"] for x in items]),
                "brightness": np.median([x["brightness"] for x in items]),
            })

print("TRACK QUALITY THRESHOLD SENSITIVITY")
print("=" * 65)
print("Total tracks:", len(tracks))

for coverage in [2, 3, 4]:
    print(f"\nMinimum coverage: {coverage}/4")

    for sharp in [30, 50, 75, 100]:
        for area in [3000, 5000, 8000]:
            passed = [
                t for t in tracks
                if t["coverage"] >= coverage
                and t["sharpness"] >= sharp
                and t["area"] >= area
                and t["confidence"] >= 0.90
            ]
            print(
                f"Sharpness >= {sharp:3} | "
                f"Area >= {area:5} | "
                f"Passing tracks: {len(passed)}"
            )

print("\nNo files were modified.")
