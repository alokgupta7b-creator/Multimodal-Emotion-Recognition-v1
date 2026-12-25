from pathlib import Path

import pandas as pd

from speech_emotion.model.label_mapping import MELD_CLASS_NAMES
from text_emotion.distilbert_model import (
    DistilBertTextPredictor,
    load_meld_frame,
)

MODEL_DIR = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "text_emotion"
    / "distilbert_power_05"
    / "best"
)

OUTPUT_DIR = MODEL_DIR.parent / "probabilities"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    print("Loading trained DistilBERT model...")
    predictor = DistilBertTextPredictor(model_dir=MODEL_DIR)

    for split in ["dev", "test"]:
        print(f"Exporting {split} probabilities...")

        frame = load_meld_frame(split)
        rows = []

        for _, row in frame.iterrows():
            result = predictor.predict(row["Utterance"])

            record = {
                "Dialogue_ID": row["Dialogue_ID"],
                "Utterance_ID": row["Utterance_ID"],
                "true_label": row["label_name"],
                "predicted_label": result["predicted_label"],
                "confidence": result["confidence"],
            }

            for emotion in MELD_CLASS_NAMES:
                record[emotion] = result["probabilities"][emotion]

            rows.append(record)

        output_path = OUTPUT_DIR / f"{split}_probabilities.csv"
        pd.DataFrame(rows).to_csv(output_path, index=False)

        print(f"Saved {len(rows)} rows to {output_path}")

if __name__ == "__main__":
    main()