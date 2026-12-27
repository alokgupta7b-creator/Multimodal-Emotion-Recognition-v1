from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from project_config import REPOSITORY_ROOT
from speech_emotion.audio_loader import load_audio
from speech_emotion.model.label_mapping import MELD_CLASS_NAMES
from speech_emotion.wav2vec2_model import preprocess_speech_waveform


def _find_backbone(configured: str | None) -> Path:
    if configured:
        path = Path(configured)
        if not (path / "config.json").is_file():
            raise FileNotFoundError(f"Wav2Vec2 backbone config not found: {path}")
        return path

    cache_root = Path.home() / ".cache" / "huggingface" / "hub" / "models--facebook--wav2vec2-base" / "snapshots"
    candidates = sorted(path.parent for path in cache_root.glob("*/config.json"))
    if not candidates:
        raise FileNotFoundError(
            "Cached facebook/wav2vec2-base was not found. Pass --backbone with a local model directory."
        )
    return candidates[-1]


def _load_records(split: str, audio_root: Path, per_class: int | None, seed: int) -> pd.DataFrame:
    manifest = pd.read_csv(
        REPOSITORY_ROOT / "datasets" / "MELD" / "manifests" / f"{split}_manifest.csv"
    )
    manifest = manifest[manifest["emotion"].isin(MELD_CLASS_NAMES)].copy()
    manifest["path"] = manifest["audio_path"].map(lambda relative: audio_root / str(relative))
    manifest = manifest[manifest["path"].map(Path.is_file)].copy()
    if manifest.empty:
        raise FileNotFoundError(f"No {split} audio files were found under {audio_root}")
    if per_class is not None:
        manifest = pd.concat(
            [
                group.sample(n=min(per_class, len(group)), random_state=seed)
                for _, group in manifest.groupby("emotion", sort=False)
            ],
            ignore_index=True,
        )
    return manifest.reset_index(drop=True)


def _embed_records(
    frame: pd.DataFrame,
    extractor: Any,
    backbone: Any,
    torch: Any,
    batch_size: int,
    split: str,
) -> tuple[np.ndarray, np.ndarray]:
    waveforms: list[np.ndarray] = []
    sample_lengths: list[int] = []
    labels: list[str] = []
    for row in frame.itertuples(index=False):
        waveform, metadata = load_audio(
            file_path=Path(row.path),
            target_sr=16000,
            min_duration=0.1,
            max_duration=60.0,
        )
        if not metadata.is_valid:
            continue
        processed, _ = preprocess_speech_waveform(
            waveform,
            sample_rate=16000,
            max_seconds=8.0,
            trim_silence=True,
        )
        if processed.size == 0:
            continue
        sample_lengths.append(int(processed.size))
        waveforms.append(processed)
        labels.append(str(row.emotion).strip().lower())

    vectors: list[np.ndarray | None] = [None] * len(waveforms)
    buckets: dict[int, list[int]] = {}
    for index, sample_length in enumerate(sample_lengths):
        bucket_seconds = min(8, max(1, int(np.ceil(sample_length / 16000))))
        buckets.setdefault(bucket_seconds, []).append(index)

    started = time.perf_counter()
    processed_count = 0
    for bucket_seconds, bucket_indices in sorted(buckets.items()):
        bucket_samples = bucket_seconds * 16000
        for offset in range(0, len(bucket_indices), batch_size):
            indices = bucket_indices[offset : offset + batch_size]
            batch_waveforms = [
                np.pad(
                    waveforms[index],
                    (0, bucket_samples - waveforms[index].size),
                )
                for index in indices
            ]
            inputs = extractor(
                batch_waveforms,
                sampling_rate=16000,
                padding=True,
                return_attention_mask=True,
                return_tensors="pt",
            )
            with torch.inference_mode():
                hidden = backbone(**inputs).last_hidden_state
            actual_lengths = torch.tensor(
                [sample_lengths[index] for index in indices],
                dtype=torch.long,
                device=hidden.device,
            )
            lengths = backbone._get_feat_extract_output_lengths(actual_lengths).clamp(
                max=hidden.shape[1]
            )
            mask = torch.arange(hidden.shape[1], device=hidden.device)[None, :] < lengths[:, None]
            expanded_mask = mask.unsqueeze(-1)
            counts = lengths.clamp(min=1).unsqueeze(-1)
            means = (hidden * expanded_mask).sum(dim=1) / counts
            variances = (
                ((hidden - means[:, None, :]) ** 2) * expanded_mask
            ).sum(dim=1) / counts
            pooled = torch.cat([means, variances.clamp(min=1e-8).sqrt()], dim=-1)
            for index, vector in zip(indices, pooled.cpu().numpy().astype(np.float32)):
                vectors[index] = vector
            processed_count += len(indices)
            if processed_count == batch_size or processed_count % (batch_size * 50) == 0:
                print(
                    f"{split}: embedded {processed_count}/{len(waveforms)}",
                    flush=True,
                )

    print(
        f"{split}: finished {len(vectors)} clips in {time.perf_counter() - started:.1f}s",
        flush=True,
    )
    completed_vectors = [vector for vector in vectors if vector is not None]
    if not completed_vectors or len(completed_vectors) != len(vectors):
        raise ValueError(f"No usable audio clips were embedded for {split}")
    return np.stack(completed_vectors), np.asarray(labels)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default=None)
    parser.add_argument("--per-class", type=int, default=350)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from transformers import AutoFeatureExtractor, Wav2Vec2Model

    torch.set_num_threads(min(8, max(1, torch.get_num_threads())))
    backbone_path = _find_backbone(args.backbone)
    extractor = AutoFeatureExtractor.from_pretrained(backbone_path, local_files_only=True)
    backbone = Wav2Vec2Model.from_pretrained(backbone_path, local_files_only=True).eval()

    audio_root = REPOSITORY_ROOT / "datasets" / "MELD_raw_acquisition" / "prepared"
    train_frame = _load_records("train", audio_root, args.per_class, args.seed)
    dev_frame = _load_records("dev", audio_root, None, args.seed)
    x_train, y_train = _embed_records(
        train_frame, extractor, backbone, torch, args.batch_size, "train"
    )
    x_dev, y_dev = _embed_records(
        dev_frame, extractor, backbone, torch, args.batch_size, "dev"
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    C=1.0,
                    random_state=args.seed,
                ),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_dev)
    report = classification_report(
        y_dev,
        predictions,
        labels=list(MELD_CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "dev_samples": int(len(y_dev)),
        "accuracy": float(accuracy_score(y_dev, predictions)),
        "macro_f1": float(f1_score(y_dev, predictions, labels=list(MELD_CLASS_NAMES), average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_dev, predictions, labels=list(MELD_CLASS_NAMES), average="weighted", zero_division=0)),
        "per_class": report,
    }

    output_dir = REPOSITORY_ROOT / "models" / "speech_emotion" / "wav2vec2_frozen_meld"
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / "linear_head.joblib"
    joblib.dump(
        {
            "pipeline": pipeline,
            "classes": list(MELD_CLASS_NAMES),
            "feature_size": int(x_train.shape[1]),
            "backbone": "facebook/wav2vec2-base",
            "backbone_path": str(backbone_path),
            "pooling": "masked_mean_and_standard_deviation",
            "training_samples": int(len(y_train)),
            "training_per_class_cap": args.per_class,
            "format_version": 1,
        },
        artifact_path,
    )
    (output_dir / "dev_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    print(f"saved checkpoint: {artifact_path}")
    print(
        json.dumps(
            {
                "training_samples": len(y_train),
                "dev_samples": len(y_dev),
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "per_class_f1": {
                    label: round(report[label]["f1-score"], 4)
                    for label in MELD_CLASS_NAMES
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
