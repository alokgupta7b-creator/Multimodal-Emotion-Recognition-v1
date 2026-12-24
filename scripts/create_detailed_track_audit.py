import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

cache_dir = Path("models/facial_experiments/mtcnn_candidate_cache/train")
output = cache_dir / "detailed_track_audit_5.jpg"

candidates = []

for file in sorted(cache_dir.glob("*.npz")):
    with np.load(file, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        if meta.get("track_count", 0) >= 2:
            candidates.append(file)

files = candidates[:5]
cards = []

for file in files:
    with np.load(file, allow_pickle=False) as data:
        crops = data["crops"]
        meta = json.loads(data["metadata"].item())

        for track in meta["tracks"]:
            for item in track["items"]:
                idx = item["crop_index"]
                crop = Image.fromarray(crops[idx]).resize((144, 144))

                label = (
                    f'{file.stem}\n'
                    f'Emotion: {meta["emotion"]}\n'
                    f'Track: {track["track_id"]} | '
                    f'Frame: {item["video_frame_index"]}\n'
                    f'Confidence: {item["confidence"]:.3f}'
                )
                cards.append((crop, label))

card_w, card_h = 260, 205
cols = 3
rows = (len(cards) + cols - 1) // cols

sheet = Image.new("RGB", (cols * card_w, rows * card_h), "white")
draw = ImageDraw.Draw(sheet)

for i, (crop, label) in enumerate(cards):
    x = (i % cols) * card_w
    y = (i // cols) * card_h
    sheet.paste(crop, (x + 5, y + 5))
    draw.multiline_text((x + 155, y + 8), label, fill="black", spacing=4)

sheet.save(output, quality=92)

print("Videos inspected:", len(files))
print("Total face crops:", len(cards))
print("Saved:", output.resolve())
