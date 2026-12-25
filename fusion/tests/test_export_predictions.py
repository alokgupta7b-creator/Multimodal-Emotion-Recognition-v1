import csv

import pytest

from fusion import MELD_LABELS
from fusion.experiments import evaluate_real as ev
from fusion.experiments import export_predictions as ex


def _fake(skip_every=0):
    n = {"i": 0}

    def predict(row):
        n["i"] += 1
        if skip_every and n["i"] % skip_every == 0:
            return None
        k = n["i"] % len(MELD_LABELS)
        return {c: (0.4 if j == k else 0.1) for j, c in enumerate(MELD_LABELS)}

    return predict


def test_export_uses_real_manifests_and_is_readable_by_evaluate_real(tmp_path):
    summary = ex.export(ex.REPO / "datasets" / "MELD", tmp_path, {"text": _fake(), "audio": _fake(skip_every=10)})
    assert summary[("test", "text")] == (2610, 0)
    assert summary[("test", "audio")][1] == 261
    for split in ex.SPLITS:
        ids, _, _ = ev.read_labels(tmp_path / f"labels_{split}.csv")
        ev.read_probs(tmp_path / f"probs_{split}_audio.csv", ids)


def test_wrong_classes_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="expected classes"):
        ex.export(ex.REPO / "datasets" / "MELD", tmp_path, {"text": lambda r: {"joy": 1.0}})


def test_no_predictions_is_an_error(tmp_path):
    def broken(row):
        raise FileNotFoundError("no wav")

    with pytest.raises(RuntimeError, match="no predictions"):
        ex.export(ex.REPO / "datasets" / "MELD", tmp_path, {"audio": broken})
    assert not (tmp_path / "probs_dev_audio.csv").exists()


def test_lfs_pointer_is_reported(tmp_path):
    (tmp_path / "model.safetensors").write_text("version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(SystemExit, match="git lfs pull"):
        ex.text_predictor(tmp_path, None)
