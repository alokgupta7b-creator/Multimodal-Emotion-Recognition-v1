"""Export dev/test probabilities from the current team models, in the layout ``evaluate_real`` reads.

Run on a machine that has the model files; this script only calls the owners' predictors and trains nothing.

    python -m fusion.experiments.export_predictions --out preds --models text
    python -m fusion.experiments.export_predictions --out preds --models audio     # needs SPEECH_ASSET_ROOT and MELD wavs
    python -m fusion.experiments.evaluate_real --data preds

Writes ``labels_<split>.csv`` and ``probs_<split>_<text|audio>.csv``. An utterance a model cannot score is left out
(fusion then treats that modality as missing); no probabilities are filled in.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional

from fusion.labels import MELD_LABELS

REPO = Path(__file__).resolve().parents[2]
SPLITS = ("dev", "test")
Predictor = Callable[[dict], Optional[Mapping[str, float]]]


def load_rows(meld_root: Path, split: str) -> list:
    """Manifest rows (ids, audio path) joined with the utterance text and label from the annotations."""
    with open(meld_root / "annotations" / f"{split}_sent_emo.csv", newline="", encoding="utf-8") as fh:
        ann = {(int(r["Dialogue_ID"]), int(r["Utterance_ID"])): r for r in csv.DictReader(fh)}
    rows = []
    with open(meld_root / "manifests" / f"{split}_manifest.csv", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            a = ann[(int(r["dialogue_id"]), int(r["utterance_id"]))]
            rows.append({**r, "text": a["Utterance"], "label": a["Emotion"].strip().lower(),
                         "audio_file": meld_root / r["audio_path"] if r.get("audio_path") else None})
    return rows


def _write(path: Path, header: list, rows: list) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def export(meld_root: Path, out: Path, predictors: Dict[str, Predictor]) -> dict:
    """Returns {(split, model): (written, skipped)}."""
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split in SPLITS:
        rows = load_rows(meld_root, split)
        _write(out / f"labels_{split}.csv", ["sample_id", "label", "dialogue_id"],
               [[r["sample_id"], r["label"], r["dialogue_id"]] for r in rows])
        for name, predict in predictors.items():
            done, errors = [], []
            for r in rows:
                try:
                    p = predict(r)
                except (ValueError, OSError) as exc:  # unreadable or rejected input: modality is missing
                    errors.append(f"{r['sample_id']}: {exc}")
                    continue
                if p is None:
                    continue
                if set(p) != set(MELD_LABELS):
                    raise ValueError(f"{name}: expected classes {list(MELD_LABELS)}, got {sorted(p)}")
                done.append([r["sample_id"], *(repr(float(p[c])) for c in MELD_LABELS)])
            if not done:
                raise RuntimeError(f"{name} {split}: no predictions produced. First errors: {errors[:3]}")
            _write(out / f"probs_{split}_{name}.csv", ["sample_id", *MELD_LABELS], done)
            summary[(split, name)] = (len(done), len(rows) - len(done))
            for e in errors[:5]:
                print(f"  skipped {e}", file=sys.stderr)
    return summary


def text_predictor(model_dir: Path, device: Optional[str]) -> Predictor:
    weights = model_dir / "model.safetensors"
    if weights.is_file() and weights.stat().st_size < 1024:
        raise SystemExit(f"{weights} is a Git LFS pointer, not the model. Run 'git lfs pull' first.")
    from text_emotion.distilbert_model import DistilBertTextPredictor

    model = DistilBertTextPredictor(model_dir, device=device)
    return lambda r: model.predict(r["text"])["probabilities"]


def audio_predictor(device: Optional[str]) -> Predictor:
    # Acoustic mode only: the combined mode uses a transcript, which would count the text twice in fusion.
    from speech_emotion.speech import EnglishSpeech, acoustic_evidence

    engine = EnglishSpeech(asr=False, device=device or "auto")

    def predict(r: dict):
        path = r["audio_file"]
        if path is None or not path.is_file():
            raise FileNotFoundError(f"audio file not found: {path}")
        evidence = acoustic_evidence(engine.predict_file(path, include_embedding=False))
        return evidence["probabilities"]

    return predict


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", nargs="+", choices=("text", "audio"), default=["text"])
    ap.add_argument("--meld-root", type=Path, default=REPO / "datasets" / "MELD")
    ap.add_argument("--text-model", type=Path, default=REPO / "models" / "text_emotion" / "distilbert_power_05" / "best")
    ap.add_argument("--device", choices=("cpu", "cuda"), default=None)
    args = ap.parse_args(argv)
    predictors = {}
    if "text" in args.models:
        predictors["text"] = text_predictor(args.text_model, args.device)
    if "audio" in args.models:
        predictors["audio"] = audio_predictor(args.device)
    for (split, name), (done, skipped) in export(args.meld_root, args.out, predictors).items():
        print(f"{split:5s} {name:6s} written {done:5d}  skipped {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
