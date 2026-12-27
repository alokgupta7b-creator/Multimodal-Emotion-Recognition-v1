"""Train an isolated CMU-MOSI acoustic sentiment candidate.

The model predicts sentiment polarity only. It does not replace or alter the
seven-class MELD emotion models used by the application.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from speech_emotion.model.classifier import SERClassifier, SERConfig
from speech_emotion.model.label_mapping import MELDLabelEncoder
from speech_emotion.training.metrics import compute_metrics
from speech_emotion.training.mosei_data import COVAREP_FEATURE_DIM
from speech_emotion.training.mosi_data import (
    MOSI_SENTIMENT_CLASSES,
    MOSIDataConfig,
    MOSIDataLoader,
)


def train_mosi_sentiment(mosi_dir: Path, output_dir: Path) -> dict[str, Any]:
    loader = MOSIDataLoader(MOSIDataConfig(mosi_dir=mosi_dir))
    train_data = loader.load_split("train")
    dev_data = loader.load_split("dev")

    train_videos = set(train_data.dialogue_ids.astype(str))
    dev_videos = set(dev_data.dialogue_ids.astype(str))
    if train_videos & dev_videos:
        raise ValueError("Video leakage between CMU-MOSI train and dev manifests")

    candidates = {
        "logreg_balanced_C0.1": SERConfig(
            classifier_type="logistic_regression",
            class_weight="balanced",
            C=0.1,
            expected_features=COVAREP_FEATURE_DIM,
        ),
        "logreg_balanced_C1.0": SERConfig(
            classifier_type="logistic_regression",
            class_weight="balanced",
            C=1.0,
            expected_features=COVAREP_FEATURE_DIM,
        ),
    }
    encoder = MELDLabelEncoder(classes=MOSI_SENTIMENT_CLASSES)
    best_name = ""
    best_model: SERClassifier | None = None
    best_dev_metrics: dict[str, Any] | None = None
    candidate_metrics: dict[str, Any] = {}

    for name, config in candidates.items():
        model = SERClassifier(config=config, label_encoder=encoder)
        started = time.perf_counter()
        model.fit(train_data.X, train_data.y)
        training_seconds = time.perf_counter() - started
        predictions = model.predict(dev_data.X)
        metrics = compute_metrics(
            dev_data.y,
            predictions,
            model_name=name,
            split_name="dev",
            classes=MOSI_SENTIMENT_CLASSES,
            training_duration_sec=training_seconds,
        ).to_dict()
        candidate_metrics[name] = metrics
        if best_dev_metrics is None or metrics["macro_f1"] > best_dev_metrics["macro_f1"]:
            best_name, best_model, best_dev_metrics = name, model, metrics

    if best_model is None or best_dev_metrics is None:
        raise RuntimeError("No CMU-MOSI sentiment candidate was trained")

    test_data = loader.load_split("test")
    test_videos = set(test_data.dialogue_ids.astype(str))
    if train_videos & test_videos or dev_videos & test_videos:
        raise ValueError("Video leakage between CMU-MOSI test and train/dev manifests")
    test_predictions = best_model.predict(test_data.X)
    test_metrics = compute_metrics(
        test_data.y,
        test_predictions,
        model_name=best_name,
        split_name="test",
        classes=MOSI_SENTIMENT_CLASSES,
    ).to_dict()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "best_sentiment.joblib"
    best_model.save(model_path)
    report = {
        "dataset": "CMU-MOSI",
        "task": "acoustic_sentiment_polarity",
        "classes": list(MOSI_SENTIMENT_CLASSES),
        "selected_model": best_name,
        "selection_metric": "dev_macro_f1",
        "dev_candidates": candidate_metrics,
        "test_metrics": test_metrics,
        "checkpoint": str(model_path),
    }
    (output_dir / "evaluation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CMU-MOSI acoustic sentiment candidates")
    parser.add_argument("--data-dir", type=Path, default=Path("datasets/CMU-MOSI"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models/speech_emotion/cmu_mosi_sentiment"),
    )
    args = parser.parse_args()
    print(json.dumps(train_mosi_sentiment(args.data_dir, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
