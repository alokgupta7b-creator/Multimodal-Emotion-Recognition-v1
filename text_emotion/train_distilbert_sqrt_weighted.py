from pathlib import Path

from text_emotion.distilbert_model import (
    DistilBertTrainingConfig,
    train_distilbert,
)


if __name__ == "__main__":
    train_distilbert(
        config=DistilBertTrainingConfig(
            use_class_weights=True,
            class_weight_power=0.5,
        ),
        output_dir=Path("models/text_emotion/distilbert_power_05"),
    )