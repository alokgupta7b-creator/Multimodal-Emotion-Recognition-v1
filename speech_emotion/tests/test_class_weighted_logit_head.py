from __future__ import annotations

import numpy as np
import pytest

from speech_emotion.experiments.class_weighted_logit_head import (
    fit_class_weighted_candidate,
    log_probability_features,
    select_train_records,
)
from speech_emotion.model.label_mapping import MELD_CLASS_NAMES


def test_log_probability_features_normalizes_rows_without_mutating_input():
    probabilities = np.array([[2.0, 1.0, 0, 0, 0, 0, 0]], dtype=np.float64)
    original = probabilities.copy()

    features = log_probability_features(probabilities)

    assert np.array_equal(probabilities, original)
    assert features.shape == probabilities.shape
    assert np.isfinite(features).all()
    assert features[0, 0] > features[0, 1] > features[0, 2]


def test_fit_class_weighted_candidate_selects_from_dev_cal_and_returns_probabilities():
    rng = np.random.default_rng(42)
    class_counts = [36, 8, 8, 18, 60, 16, 14]
    train_y = np.concatenate([np.full(count, index) for index, count in enumerate(class_counts)])
    train_logits = rng.normal(0.0, 0.5, (len(train_y), len(MELD_CLASS_NAMES)))
    train_logits[np.arange(len(train_y)), train_y] += 1.2
    train_probs = np.exp(train_logits - train_logits.max(axis=1, keepdims=True))
    train_probs /= train_probs.sum(axis=1, keepdims=True)

    cal_y = np.tile(np.arange(len(MELD_CLASS_NAMES)), 5)
    cal_logits = rng.normal(0.0, 0.5, (len(cal_y), len(MELD_CLASS_NAMES)))
    cal_logits[np.arange(len(cal_y)), cal_y] += 0.8
    cal_probs = np.exp(cal_logits - cal_logits.max(axis=1, keepdims=True))
    cal_probs /= cal_probs.sum(axis=1, keepdims=True)

    model, report = fit_class_weighted_candidate(
        train_probs,
        train_y,
        cal_probs,
        cal_y,
        c_values=(0.01, 0.1),
    )
    adjusted = model.predict_proba(log_probability_features(cal_probs))

    assert model.class_weight == "balanced"
    assert report["fit_split"] == "train"
    assert report["selection_split"] == "dev_cal"
    assert report["dev_cal_samples"] == len(cal_y)
    assert report["selected_C"] in (0.01, 0.1)
    assert len(report["candidate_scores"]) == 2
    assert np.allclose(adjusted.sum(axis=1), 1.0)
    assert np.isfinite(adjusted).all()


def test_log_probability_features_rejects_invalid_probability_rows():
    with pytest.raises(ValueError, match="positive mass"):
        log_probability_features(np.zeros((1, len(MELD_CLASS_NAMES))))


def test_select_train_records_caps_common_classes_and_keeps_all_rare_items():
    records = [
        {"sample_id": f"common-{index}", "label": 0}
        for index in range(8)
    ] + [
        {"sample_id": f"rare-{index}", "label": 1}
        for index in range(2)
    ]

    selected = select_train_records(records, max_per_class=3, seed=42)
    repeated = select_train_records(records, max_per_class=3, seed=42)

    assert [record["sample_id"] for record in selected] == [record["sample_id"] for record in repeated]
    assert sum(record["label"] == 0 for record in selected) == 3
    assert sum(record["label"] == 1 for record in selected) == 2
    assert all(any(record["sample_id"] == f"rare-{index}" for record in selected) for index in range(2))
