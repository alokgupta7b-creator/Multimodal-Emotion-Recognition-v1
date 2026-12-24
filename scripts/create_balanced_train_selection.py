import pandas as pd
from pathlib import Path

manifest = pd.read_csv("datasets/MELD/manifests/train_manifest.csv")

cache_dir = Path("models/facial_experiments/mtcnn_candidate_cache/train")
output = Path("models/facial_experiments/mtcnn_candidate_cache/train_selection_140.csv")

cached = {f.stem for f in cache_dir.glob("*.npz")}

eligible = manifest[
    (manifest["video_status"] == "ok")
    & (~manifest["sample_id"].isin(cached))
]

selected = (
    eligible.groupby("emotion", group_keys=False)
    .sample(n=20, random_state=42)
    .sort_values(["emotion", "sample_id"])
)

selected.to_csv(output, index=False)

print("Selection saved:", output)
print("Selected videos:", len(selected))
print(selected["emotion"].value_counts().sort_index().to_string())
