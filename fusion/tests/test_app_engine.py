import numpy as np
import pytest

from fusion import MELD_LABELS
from fusion.experiments import compare_app_fusion as cmp
from fusion.experiments import export_predictions as ex


def _fake(seed):
    rng = np.random.default_rng(seed)
    return lambda row: dict(zip(MELD_LABELS, rng.dirichlet(np.ones(7))))


def test_compare_and_saved_fuser_work_in_the_app_engine(tmp_path):
    pytest.importorskip("api.fusion")
    from fusion.app_engine import ReliabilityFusionEngine

    ex.export(ex.REPO / "datasets" / "MELD", tmp_path, {"text": _fake(0), "audio": _fake(1)})
    res = cmp.compare(tmp_path, save=tmp_path / "fuser.json")
    assert res["fusion_package_test"]["n"] == res["app_rules_test"]["n"] == 2610
    engine = ReliabilityFusionEngine.load(tmp_path / "fuser.json")
    p = {c: 1 / 7 for c in MELD_LABELS}
    out = engine.fuse(text_probabilities=p, audio_exclusion_reason="No audio file provided")
    assert out.modalities_available == {"text": True, "audio": False, "video": False}
    assert out.exclusion_reasons["audio"] == "No audio file provided"
    assert abs(sum(out.probabilities.values()) - 1) < 1e-9
    with pytest.raises(ValueError):
        engine.fuse()
