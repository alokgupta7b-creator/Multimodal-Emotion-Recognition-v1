from pathlib import Path

from text_emotion.distilbert_model import (
    DistilBertTrainingConfig,
    train_distilbert,
)


if __name__ == "__main__":
    config = DistilBertTrainingConfig(learning_rate=1e-5)
    train_distilbert(
        config=config,
        output_dir=Path("models/text_emotion/distilbert_experiment"),
    )