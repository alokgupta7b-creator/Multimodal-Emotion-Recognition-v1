import tempfile
import unittest
from pathlib import Path

import pandas as pd

from speech_emotion.training.mosi_data import MOSI_SENTIMENT_CLASSES
from speech_emotion.training.mosei_data import COVAREP_FEATURE_NAMES
from speech_emotion.training.mosi_data import MOSIDataConfig, MOSIDataLoader
from speech_emotion.train_mosi_sentiment import train_mosi_sentiment


class TestMosiDataLoader(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.manifest_dir = self.root / "manifests"
        self.cache_dir = self.root / "features" / "covarep_pooled"
        self.manifest_dir.mkdir(parents=True)
        self.cache_dir.mkdir(parents=True)
        self.loader = MOSIDataLoader(
            MOSIDataConfig(mosi_dir=self.root, cache_dir=self.cache_dir)
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def _write_split(self, split, video_id, score, label):
        sample_id = f"{video_id}_0"
        pd.DataFrame([{
            "sample_id": sample_id,
            "split": split,
            "video_id": video_id,
            "clip_id": 0,
            "start_time": 0.0,
            "end_time": 1.0,
            "sentiment": score,
            "sentiment_discrete": label,
        }]).to_csv(self.manifest_dir / f"{split}_manifest.csv", index=False)
        features = {name: float(index) for index, name in enumerate(COVAREP_FEATURE_NAMES)}
        pd.DataFrame([{"sample_id": sample_id, **features}]).to_csv(
            self.cache_dir / f"{split}_covarep.csv", index=False
        )

    def test_load_split_returns_three_class_sentiment_and_aligned_features(self):
        self._write_split("train", "train_video", -1.0, "negative")
        split = self.loader.load_split("train")

        self.assertEqual(split.y, ["negative"])
        self.assertEqual(split.feature_dim, len(COVAREP_FEATURE_NAMES))
        self.assertEqual(split.class_distribution["negative"], 1)

    def test_manifest_sentiment_must_match_score(self):
        self._write_split("train", "train_video", -1.0, "positive")
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.loader.load_split("train")

    def test_training_saves_independent_three_class_candidate(self):
        labels = [("negative", -1.0), ("neutral", 0.0), ("positive", 1.0)]
        for split in ("train", "dev", "test"):
            manifest_rows = []
            feature_rows = []
            for class_index, (label, score) in enumerate(labels):
                video_id = f"{split}_{label}"
                sample_id = f"{video_id}_0"
                manifest_rows.append({
                    "sample_id": sample_id,
                    "split": split,
                    "video_id": video_id,
                    "clip_id": 0,
                    "start_time": 0.0,
                    "end_time": 1.0,
                    "sentiment": score,
                    "sentiment_discrete": label,
                })
                feature = {name: 0.0 for name in COVAREP_FEATURE_NAMES}
                feature[COVAREP_FEATURE_NAMES[class_index]] = 1.0
                feature_rows.append({"sample_id": sample_id, **feature})
            pd.DataFrame(manifest_rows).to_csv(
                self.manifest_dir / f"{split}_manifest.csv", index=False
            )
            pd.DataFrame(feature_rows).to_csv(
                self.cache_dir / f"{split}_covarep.csv", index=False
            )

        report = train_mosi_sentiment(self.root, self.root / "candidate")

        self.assertEqual(report["task"], "acoustic_sentiment_polarity")
        self.assertEqual(report["classes"], list(MOSI_SENTIMENT_CLASSES))
        self.assertEqual(report["test_metrics"]["num_samples"], 3)
        self.assertTrue((self.root / "candidate" / "best_sentiment.joblib").is_file())
        self.assertTrue((self.root / "candidate" / "evaluation.json").is_file())


if __name__ == "__main__":
    unittest.main()
