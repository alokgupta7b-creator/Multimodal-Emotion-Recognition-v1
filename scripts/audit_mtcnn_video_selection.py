import json
from pathlib import Path
import numpy as np

root = Path("models/facial_experiments/mtcnn_candidate_cache/train")

eligible_videos = []
ambiguous_videos = []
rejected_videos = []

for path in sorted(root.glob("*.npz")):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        passed = []

        for track in meta.get("tracks", []):
            items = track.get("items", [])
            if not items:
                continue

            coverage = len(items)
            sharpness = np.median([x["sharpness"] for x in items])
            area = np.median([x["area"] for x in items])
            confidence = np.mean([x["confidence"] for x in items])

            if (
                coverage >= 3
                and sharpness >= 75
                and area >= 5000
                and confidence >= 0.90
            ):
                passed.append(track["track_id"])

        if len(passed) == 1:
            eligible_videos.append(path.stem)
        elif len(passed) > 1:
            ambiguous_videos.append((path.stem, passed))
        else:
            rejected_videos.append(path.stem)

print("VIDEO-LEVEL SELECTION REPORT")
print("=" * 55)
print("Total videos:", 160)
print("One qualifying track:", len(eligible_videos))
print("Multiple qualifying tracks:", len(ambiguous_videos))
print("No qualifying tracks:", len(rejected_videos))

print("\nMULTI-TRACK AMBIGUOUS VIDEOS:")
for video, tracks in ambiguous_videos:
    print(video, "| qualifying tracks:", tracks)

print("\nNo files were modified.")
