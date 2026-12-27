"""Missing, noisy and conflicting inputs, on real test predictions.

    python -m fusion.experiments.robustness_real --data preds --config fusion/results/config_v1.json --out out.json

The predictions are real; the damage is SIMULATED (done to the probability vectors, not to the audio, video or text).
Both fusers are fitted on clean dev data and never see the damage beforehand. Agreement groups use undamaged outputs.
"""

from __future__ import annotations

import argparse
import itertools
import json
import warnings
from pathlib import Path

import numpy as np

from fusion import FusionConfig, ReliabilityAwareFuser, accuracy, macro_f1
from fusion.experiments import evaluate_real as ev

K = ev.K
SEEDS = 5


def damage(P: np.ndarray, kind: str, rng, share: float = 0.3) -> np.ndarray:
    """Damage a random share of the rows that have an output. ``noise``: random probabilities.
    ``wrong``: a confident (0.9) vote for a random class."""
    out = P.copy()
    rows = np.flatnonzero(np.isfinite(P).all(axis=1))
    rows = rng.choice(rows, int(round(share * len(rows))), replace=False)
    if kind == "noise":
        out[rows] = rng.dirichlet(np.ones(K), size=len(rows))
    else:
        bad = np.full((len(rows), K), 0.1 / (K - 1))
        bad[np.arange(len(rows)), rng.integers(0, K, len(rows))] = 0.9
        out[rows] = bad
    return out


def score(y, result):
    pred = result.pred
    return {"accuracy": float(accuracy(y, pred)), "macro_f1": float(macro_f1(y, pred, K))}


def run(data: Path, config: dict) -> dict:
    split = {}
    for s in ("dev", "test"):
        ids, y, _ = ev.read_labels(data / f"labels_{s}.csv")
        split[s] = (y, {m: ev.read_probs(data / f"probs_{s}_{m}.csv", ids) for m in ("text", "audio", "face")})
    (y_dev, dev), (y, test) = split["dev"], split["test"]
    res = ev.evaluate(data, config=config)
    name = res["candidates"]["selected_on_dev"]
    base = FusionConfig.from_dict(config)
    fusers = {"this_package": ReliabilityAwareFuser(ev.candidates(base)[name]),
              "equal_weight": ReliabilityAwareFuser(base.equal_weight_baseline())}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fusers["this_package"].fit(dev, y_dev)

    def both(inputs):
        return {k: score(y, f.fuse_batch(inputs)) for k, f in fusers.items()}

    out = {"selected_on_dev": name, "clean": both(test), "missing": {}, "damaged": {}}
    for r in (1, 2):
        for gone in itertools.combinations(test, r):
            kept = {m: (None if m in gone else p) for m, p in test.items()}
            out["missing"]["without " + " and ".join(gone)] = both(kept)
    for kind in ("noise", "wrong"):
        for m in test:
            runs = [both({**test, m: damage(test[m], kind, np.random.default_rng(seed))}) for seed in range(SEEDS)]
            out["damaged"][f"{kind} {m}"] = {
                k: {met: float(np.mean([x[k][met] for x in runs])) for met in ("accuracy", "macro_f1")} for k in fusers}

    ok = np.all([np.isfinite(test[m]).all(axis=1) for m in test], axis=0)
    votes = np.stack([np.nan_to_num(test[m]).argmax(axis=1) for m in test])
    distinct = np.array([len(set(votes[:, i])) for i in range(len(y))])
    fused = fusers["this_package"].fuse_batch(test).pred
    text = votes[list(test).index("text")]
    out["agreement"] = {
        label: {"n": int(sel.sum()), "fused_accuracy": float((fused[sel] == y[sel]).mean()),
                "text_accuracy": float((text[sel] == y[sel]).mean())}
        for label, sel in (("all three agree", ok & (distinct == 1)), ("two agree", ok & (distinct == 2)),
                           ("all three differ", ok & (distinct == 3)))}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    res = run(a.data, json.loads(a.config.read_text()))
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
