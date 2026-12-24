from pathlib import Path

from text_emotion.distilbert_model import train_distilbert


if __name__ == "__main__":
    train_distilbert(
        output_dir=Path("models/text_emotion/distilbert_baseline")
    )