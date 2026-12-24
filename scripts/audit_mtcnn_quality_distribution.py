import json
from pathlib import Path
import numpy as np

root = Path("models/facial_experiments/mtcnn_candidate_cache/train")

confidence = []
area = []
sharpness = []
brightness = []
track_counts = []
coverage = []

for path in sorted(root.glob("*.npz")):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        tracks = meta.get("tracks", [])

        track_counts.append(len(tracks))

        for track in tracks:
            items = track.get("items", [])
            coverage.append(len(items))

            for item in items:
                confidence.append(item["confidence"])
                area.append(item["area"])
                sharpness.append(item["sharpness"])
                brightness.append(item["brightness"])

def report(name, values):
    a = np.asarray(values, dtype=float)
    if len(a) == 0:
        print(name, ": NO DATA")
        return

    print(
        f"{name}: count={len(a)}, "
        f"min={np.min(a):.2f}, "
        f"p25={np.percentile(a, 25):.2f}, "
        f"median={np.median(a):.2f}, "
        f"p75={np.percentile(a, 75):.2f}, "
        f"max={np.max(a):.2f}"
    )

print("MTCNN CACHE QUALITY AUDIT")
print("=" * 65)
print("Videos:", len(track_counts))
print("Total tracks:", sum(track_counts))
print("Videos with zero tracks:", sum(x == 0 for x in track_counts))
print("Videos with multiple tracks:", sum(x > 1 for x in track_counts))

print("\nTRACK COVERAGE")
for n in sorted(set(coverage)):
    print(f"Tracks with {n}/4 detections: {coverage.count(n)}")

print("\nDETECTION QUALITY DISTRIBUTIONS")
report("Confidence", confidence)
report("Face area", area)
report("Sharpness", sharpness)
report("Brightness", brightness)
