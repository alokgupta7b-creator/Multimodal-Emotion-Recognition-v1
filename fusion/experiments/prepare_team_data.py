"""Build the ``evaluate_real`` folder from the prediction files the team has in this repository.

    python -m fusion.experiments.prepare_team_data --out preds
    python -m fusion.experiments.compare_app_fusion --data preds --save fuser.json

Only ids are rewritten (to ``<split>_dia<D>_utt<U>``); probabilities are copied unchanged. The labels written by the
text owner are checked against the MELD annotations, and a mismatch stops the run.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from fusion.experiments import export_predictions as ex
from fusion.labels import MELD_LABELS

TEXT = "models/text_emotion/distilbert_power_05/probabilities/{split}_probabilities.csv"
AUDIO = "features/fusion/speech_{split}_probabilities.csv"
FACE = "features/fusion/visual_{split}_probabilities.csv"


def sample_id(split: str, row: dict) -> str:
    if "sample_id" in row:
        sid = row["sample_id"]
        return sid if sid.startswith(f"{split}_") else f"{split}_{sid}"
    return f"{split}_dia{int(row['Dialogue_ID'])}_utt{int(row['Utterance_ID'])}"


def prepare(out: Path, repo: Path = ex.REPO) -> dict:
    ex.export(repo / "datasets" / "MELD", out, {})  # labels only
    counts = {}
    for split in ex.SPLITS:
        with open(out / f"labels_{split}.csv", newline="", encoding="utf-8") as fh:
            labels = {r["sample_id"]: r["label"] for r in csv.DictReader(fh)}
        for name, pattern in (("text", TEXT), ("audio", AUDIO), ("face", FACE)):
            with open(repo / pattern.format(split=split), newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            done = []
            for r in rows:
                sid = sample_id(split, r)
                if sid not in labels:
                    raise ValueError(f"{name} {split}: unknown utterance {sid}")
                if "true_label" in r and r["true_label"] != labels[sid]:
                    raise ValueError(f"{name} {split}: label mismatch for {sid}")
                done.append([sid, *(r[c] for c in MELD_LABELS)])
            ex._write(out / f"probs_{split}_{name}.csv", ["sample_id", *MELD_LABELS], done)
            counts[(split, name)] = len(done)
    return counts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    for (split, name), n in prepare(ap.parse_args(argv).out).items():
        print(f"{split:5s} {name:6s} {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
