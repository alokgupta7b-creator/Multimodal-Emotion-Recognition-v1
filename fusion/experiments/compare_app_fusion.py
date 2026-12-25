"""Compare this package with the app's rule-based fusion on the same test files.

    python -m fusion.experiments.compare_app_fusion --data preds --save fuser.json

``--data`` has the same layout as for ``evaluate_real``. The configuration is selected on dev by ``evaluate_real``;
both engines are then scored on the same test rows. ``--save`` writes the fitted fuser for ``fusion.app_engine``.
The app's rules were tuned on the models of their time, so re-run this whenever a model changes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from api.multimodal_extension import ExtendedMultimodalFusionEngine
from fusion import FusionConfig, MELD_LABELS, ReliabilityAwareFuser
from fusion.errors import FusionInputError
from fusion.experiments import evaluate_real as ev


def app_probs(test: dict, n: int) -> np.ndarray:
    """Run the app's engine row by row. All-NaN row = no usable modality."""
    engine = ExtendedMultimodalFusionEngine()
    out = np.full((n, len(MELD_LABELS)), np.nan)
    for i in range(n):
        row = {}
        for m, arg in (("text", "text_probabilities"), ("audio", "audio_probabilities"), ("face", "video_probabilities")):
            p = test.get(m)
            if p is not None and np.isfinite(p[i]).all() and (p[i] >= 0).all() and p[i].sum() > 0:
                row[arg] = p[i] / p[i].sum()
        if row:
            r = engine.fuse(**row)
            out[i] = [r.probabilities[c] for c in MELD_LABELS]
    return out


def compare(data_dir: Path, save: Path | None = None, strip_split_prefix: bool = False,
            config: dict | None = None) -> dict:
    res = ev.evaluate(data_dir, config=config, strip_split_prefix=strip_split_prefix)
    mods = res["modalities_with_predictions"]
    ids, probs = {}, {}
    for split in ("dev", "test"):
        ids[split], y, g = ev.read_labels(Path(data_dir) / f"labels_{split}.csv")
        prefix = f"{split}_" if strip_split_prefix else None
        probs[split] = {m: ev.read_probs(Path(data_dir) / f"probs_{split}_{m}.csv", ids[split], prefix) for m in mods}
        if split == "dev":
            y_dev = y
        else:
            y_te, g_te = y, g
    name = res["candidates"]["selected_on_dev"]
    fuser = ReliabilityAwareFuser(ev.candidates(FusionConfig.from_dict(config) if config else FusionConfig())[name])
    fuser.fit(probs["dev"], y_dev)
    ours = fuser.fuse_batch(probs["test"])
    theirs = app_probs(probs["test"], len(y_te))
    theirs_pred = np.where(np.isfinite(theirs).all(axis=1), np.argmax(np.nan_to_num(theirs), axis=1), -1)
    if save:
        fuser.save(save)
    return {"selected_on_dev": name, "modalities": mods,
            "fusion_package_test": ev.report(y_te, ours.probs),
            "app_rules_test": ev.report(y_te, theirs),
            "package_minus_app": ev.paired_bootstrap(y_te, g_te, ours.pred, theirs_pred)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--save", type=Path)
    ap.add_argument("--config", type=Path, help="FusionConfig JSON, e.g. fusion/results/config_v1.json")
    ap.add_argument("--strip-split-prefix", action="store_true")
    a = ap.parse_args(argv)
    try:
        config = json.loads(a.config.read_text()) if a.config else None
        res = compare(a.data, a.save, a.strip_split_prefix, config)
    except FusionInputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for key in ("fusion_package_test", "app_rules_test"):
        r = res[key]
        print(f"{key:22s} n={r['n']} accuracy={r['accuracy']:.3f} macro_f1={r['macro_f1']:.3f}")
    print(json.dumps({"selected_on_dev": res["selected_on_dev"], "package_minus_app": res["package_minus_app"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
