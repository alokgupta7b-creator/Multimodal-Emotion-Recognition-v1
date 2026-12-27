"""CMU-MOSI acoustic sentiment data loader using pooled COVAREP features."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from speech_emotion.training.data import DatasetSplit
from speech_emotion.training.mosei_data import (
    COVAREP_FEATURE_DIM,
    COVAREP_FEATURE_NAMES,
    MOSEICovarepExtractor,
)

MOSI_SENTIMENT_CLASSES: Tuple[str, ...] = ("negative", "neutral", "positive")
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MOSI_DIR = Path(
    os.environ.get("MOSI_DIR", str(REPO_ROOT / "datasets" / "CMU-MOSI"))
)


@dataclass
class MOSIDataConfig:
    """Paths and split-validation options for local CMU-MOSI files."""

    mosi_dir: Path = DEFAULT_MOSI_DIR
    csd_path: Optional[Path] = None
    cache_dir: Optional[Path] = None
    verify_split_isolation: bool = True

    def __post_init__(self) -> None:
        self.mosi_dir = Path(self.mosi_dir)
        self.csd_path = (
            Path(self.csd_path)
            if self.csd_path
            else self.mosi_dir / "features" / "CMU_MOSI_COVAREP.csd"
        )
        self.cache_dir = (
            Path(self.cache_dir)
            if self.cache_dir
            else self.mosi_dir / "features" / "covarep_pooled"
        )


class MOSIDataLoader:
    """Load split-safe three-class sentiment targets and aligned COVAREP features."""

    def __init__(self, config: Optional[MOSIDataConfig] = None) -> None:
        self.config = config or MOSIDataConfig()
        self.extractor = MOSEICovarepExtractor(
            csd_path=self.config.csd_path or self.config.mosi_dir / "features" / "CMU_MOSI_COVAREP.csd",
            cache_dir=self.config.cache_dir or self.config.mosi_dir / "features" / "covarep_pooled",
        )

    def load_manifest(self, split: str) -> pd.DataFrame:
        norm_split = split.strip().lower()
        if norm_split not in {"train", "dev", "test"}:
            raise ValueError(f"Invalid CMU-MOSI split {split!r}")
        path = self.config.mosi_dir / "manifests" / f"{norm_split}_manifest.csv"
        if not path.is_file():
            raise FileNotFoundError(f"CMU-MOSI manifest not found: {path}")

        frame = pd.read_csv(path)
        required = {
            "sample_id", "split", "video_id", "clip_id", "start_time", "end_time",
            "sentiment", "sentiment_discrete",
        }
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"CMU-MOSI manifest missing columns: {sorted(missing)}")
        if frame["sample_id"].duplicated().any():
            raise ValueError(f"Duplicate sample_id values in {path.name}")
        if set(frame["split"].astype(str).str.lower()) != {norm_split}:
            raise ValueError(f"Manifest {path.name} contains rows assigned to another split")

        sentiment = pd.to_numeric(frame["sentiment"], errors="coerce")
        if sentiment.isna().any() or not np.isfinite(sentiment.to_numpy()).all():
            raise ValueError(f"Manifest {path.name} contains invalid sentiment scores")
        if ((sentiment < -3.0) | (sentiment > 3.0)).any():
            raise ValueError(f"Manifest {path.name} has sentiment scores outside [-3, 3]")
        expected = np.where(sentiment < 0, "negative", np.where(sentiment > 0, "positive", "neutral"))
        actual = frame["sentiment_discrete"].astype(str).str.strip().str.lower().to_numpy()
        if not np.array_equal(expected, actual):
            raise ValueError(f"Manifest {path.name} has sentiment labels inconsistent with scores")
        frame["sentiment"] = sentiment
        frame["sentiment_discrete"] = actual
        return frame

    def load_split(self, split: str, force_recompute_features: bool = False) -> DatasetSplit:
        norm_split = split.strip().lower()
        manifest = self.load_manifest(norm_split)
        features = self.extractor.extract_and_pool_split(
            manifest_df=manifest,
            split=norm_split,
            force_recompute=force_recompute_features,
        )
        merged = manifest.merge(features, on="sample_id", how="inner", validate="one_to_one", sort=False)
        if merged.empty:
            raise ValueError(f"No aligned CMU-MOSI acoustic features found for {norm_split}")

        missing_features = set(COVAREP_FEATURE_NAMES) - set(merged.columns)
        if missing_features:
            raise ValueError(
                f"CMU-MOSI {norm_split} features missing COVAREP columns: "
                f"{sorted(missing_features)[:5]}"
            )
        feature_matrix = merged[COVAREP_FEATURE_NAMES].to_numpy(dtype=np.float64)
        if feature_matrix.shape[1] != COVAREP_FEATURE_DIM:
            raise ValueError(
                f"Expected {COVAREP_FEATURE_DIM} COVAREP features, got {feature_matrix.shape[1]}"
            )
        if not np.isfinite(feature_matrix).all():
            raise ValueError(f"Non-finite COVAREP feature values in CMU-MOSI {norm_split} split")

        found_ids = set(merged["sample_id"].astype(str))
        missing_records = manifest[~manifest["sample_id"].astype(str).isin(found_ids)].to_dict(orient="records")
        labels = merged["sentiment_discrete"].astype(str).tolist()
        class_distribution = {label: labels.count(label) for label in MOSI_SENTIMENT_CLASSES}
        return DatasetSplit(
            split=norm_split,
            sample_ids=merged["sample_id"].astype(str).tolist(),
            X=feature_matrix,
            y=labels,
            dialogue_ids=merged["video_id"].astype(str).to_numpy(),
            utterance_ids=merged["clip_id"].astype(str).to_numpy(),
            missing_records=missing_records,
            class_distribution=class_distribution,
            metadata=merged,
        )

    def load_all_splits(
        self, force_recompute_features: bool = False
    ) -> tuple[DatasetSplit, DatasetSplit, DatasetSplit]:
        train, dev, test = (
            self.load_split(split, force_recompute_features)
            for split in ("train", "dev", "test")
        )
        if self.config.verify_split_isolation:
            split_videos = {
                name: set(data.dialogue_ids.astype(str))
                for name, data in (("train", train), ("dev", dev), ("test", test))
            }
            for first, second in (("train", "dev"), ("train", "test"), ("dev", "test")):
                overlap = split_videos[first] & split_videos[second]
                if overlap:
                    raise ValueError(
                        f"Video leakage between CMU-MOSI {first} and {second}: {len(overlap)} videos"
                    )
        return train, dev, test
