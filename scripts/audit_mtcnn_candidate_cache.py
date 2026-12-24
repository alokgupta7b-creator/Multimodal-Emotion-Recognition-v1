import json
from pathlib import Path
import numpy as np
import pandas as pd

cache_dir = Path("models/facial_experiments/mtcnn_candidate_cache/train")
files = sorted(cache_dir.glob("*.npz"))

rows = []
total_crops = 0

for file in files:
    with np.load(file, allow_pickle=False) as data:
        metadata = json.loads(data["metadata"].item())
        total_crops += data["crops"].shape[0]

        rows.append({
            "sample_id": file.stem,
            "emotion": metadata.get("emotion"),
            "tracks": metadata.get("track_count"),
            "detections": metadata.get("detection_count"),
        })

df = pd.DataFrame(rows)

print("Total cached videos:", len(df))
print("\nEmotion distribution:")
print(df["emotion"].value_counts().sort_index().to_string())

print("\nTrack distribution:")
print(df["tracks"].value_counts().sort_index().to_string())

print("\nTotal candidate crops:", total_crops)
