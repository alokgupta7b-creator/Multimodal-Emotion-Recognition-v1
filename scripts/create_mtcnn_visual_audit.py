import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

cache_dir = Path("models/facial_experiments/mtcnn_candidate_cache/train")
output = Path("models/facial_experiments/mtcnn_candidate_cache/visual_audit_12.jpg")

files = sorted(cache_dir.glob("*.npz"))[:12]

cell_w, cell_h = 240, 145
cols = 3
rows = (len(files) + cols - 1) // cols

sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
draw = ImageDraw.Draw(sheet)

for i, file in enumerate(files):
    with np.load(file, allow_pickle=False) as data:
        crops = data["crops"]
        meta = json.loads(data["metadata"].item())

        x = (i % cols) * cell_w
        y = (i // cols) * cell_h

        draw.text((x + 5, y + 3),
                  f'{file.stem} | {meta["emotion"]} | tracks={meta["track_count"]}',
                  fill="black")

        if len(crops):
            crop = Image.fromarray(crops[0]).resize((96, 96))
            sheet.paste(crop, (x + 5, y + 28))
        else:
            draw.text((x + 5, y + 45), "NO FACE CROP", fill="red")

sheet.save(output, quality=90)
print("Saved:", output.resolve())
