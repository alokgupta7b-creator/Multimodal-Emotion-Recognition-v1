from __future__ import annotations

import numpy as np
import pytest

from speech_emotion.experiments.rare_class_calibration import (
    apply_class_bias,
    fit_class_bias_candidate,
)
from speech_emotion.model.label_mapping import MELD_CLASS_NAMES


def test_apply_class_bias_returns_normalized_probabilities_and_does_not_mutate_input():
    probabilities = np.full((2, len(MELD_CLASS_NAMES)), 1.0 / len(MELD_CLASS_NAMES))
    original = probabilities.copy()
    bias = np.zeros(len(MELD_CLASS_NAMES))
    bias[1] = 1.0

    adjusted = apply_class_bias(probabilities, bias)

    assert np.allclose(probabilities, original)
    assert np.allclose(adjusted.sum(axis=1), 1.0)
    assert np.all(adjusted[:, 1] > probabilities[:, 1])


def test_fit_class_bias_candidate_uses_grouped_cv_and_returns_finite_centered_bias():
    classes = len(MELD_CLASS_NAMES)
    labels = np.tile(np.arange(classes), 15)
    groups = np.repeat([f"dialogue-{index}" for index in range(15)], classes)
    logits = np.full((len(labels), classes), -1.0)
    logits[np.arange(len(labels)), labels] = 1.0
    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)

    bias, report = fit_class_bias_candidate(probabilities, labels, groups)

    assert bias.shape == (classes,)
    assert np.isfinite(bias).all()
    assert float(bias.mean()) == pytest.approx(0.0, abs=1e-10)
    assert report["selection_split"] == "dev_cal"
    assert report["fit_samples"] == len(labels)
    assert report["fit_dialogues"] == 15
    assert len(report["candidate_scores"]) == 10
