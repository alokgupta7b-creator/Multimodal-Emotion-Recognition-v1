import numpy as np

from fusion.experiments import robustness_real as rr


def test_damage_changes_only_the_requested_share_and_keeps_missing_rows():
    rng = np.random.default_rng(0)
    P = rng.dirichlet(np.ones(7), size=100)
    P[:10] = np.nan
    for kind in ("noise", "wrong"):
        D = rr.damage(P, kind, np.random.default_rng(1))
        assert np.isnan(D[:10]).all()
        assert (np.abs(D[10:] - P[10:]).max(axis=1) > 0).sum() == 27
        assert np.allclose(D[10:].sum(axis=1), 1)
