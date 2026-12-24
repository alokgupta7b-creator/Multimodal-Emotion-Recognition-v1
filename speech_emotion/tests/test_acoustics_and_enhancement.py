"""Unit tests for speech_emotion.acoustics and speech_emotion.enhancement."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from speech_emotion.acoustics import (
    ACOUSTIC_FEATURE_DIM,
    ACOUSTIC_FEATURE_NAMES,
    detect_audio_clipping,
    detect_voice_activity,
    estimate_snr_db,
    extract_acoustic_features,
    extract_acoustic_vector,
    extract_acoustics_from_file,
)
from speech_emotion.audio_loader import AudioLoadStatus, write_wav
from speech_emotion.enhancement import (
    assess_audio_quality,
    compute_acoustic_preservation,
    enhance_speech_waveform,
)


class TestAcousticsAndEnhancement(unittest.TestCase):
    def _voiced_bursts(self, sr: int = 16000, amp: float = 0.25) -> np.ndarray:
        t1 = np.linspace(0.0, 0.7, int(0.7 * sr), endpoint=False)
        b1 = amp * np.sin(2.0 * np.pi * 160.0 * t1) * (0.6 + 0.4 * np.sin(2.0 * np.pi * 4.0 * t1))
        gap = np.zeros(int(0.35 * sr), dtype=np.float32)
        t2 = np.linspace(0.0, 0.7, int(0.7 * sr), endpoint=False)
        b2 = amp * np.sin(2.0 * np.pi * 220.0 * t2) * (0.6 + 0.4 * np.sin(2.0 * np.pi * 4.0 * t2))
        return np.concatenate([b1, gap, b2]).astype(np.float32)

    def test_normal_speech_acoustics_and_finiteness(self) -> None:
        wav = self._voiced_bursts()
        feats = extract_acoustic_features(wav, sample_rate=16000)
        vec = extract_acoustic_vector(wav, sample_rate=16000)
        self.assertEqual(vec.shape, (ACOUSTIC_FEATURE_DIM,))
        self.assertEqual(len(feats), ACOUSTIC_FEATURE_DIM)
        self.assertTrue(np.all(np.isfinite(vec)))
        self.assertGreater(feats["f0_mean_hz"], 100.0)
        self.assertLess(feats["f0_mean_hz"], 300.0)
        self.assertGreater(feats["voiced_ratio"], 0.2)
        self.assertGreaterEqual(feats["pause_count"], 1.0)
        self.assertGreater(feats["audio_duration_s"], 1.6)
        self.assertEqual(feats["low_volume_flag"], 0.0)

    def test_silence_handling(self) -> None:
        silent = np.zeros(16000 * 2, dtype=np.float32)
        vad = detect_voice_activity(silent, sample_rate=16000, prefer_silero=False)
        self.assertEqual(vad.speech_ratio, 0.0)
        self.assertEqual(len(vad.segments), 0)
        vec = extract_acoustic_vector(silent, sample_rate=16000)
        self.assertTrue(np.all(np.isfinite(vec)))
        q = assess_audio_quality(silent, sample_rate=16000)
        self.assertEqual(q.audio_quality_score, 0.0)
        self.assertTrue(q.has_insufficient_speech)
        self.assertTrue(q.is_low_volume)

    def test_noisy_and_low_volume_coaching(self) -> None:
        rng = np.random.default_rng(7)
        speech = self._voiced_bursts(amp=0.20)
        noise = rng.normal(0.0, 0.12, size=len(speech)).astype(np.float32)
        noisy = np.clip(speech + noise, -0.99, 0.99).astype(np.float32)
        q_noisy = assess_audio_quality(noisy, sample_rate=16000)
        self.assertLess(q_noisy.estimated_snr_db, 12.0)
        self.assertTrue(q_noisy.has_excessive_noise)
        self.assertIn("excessive_background_noise", q_noisy.defect_flags)

        quiet = speech * 0.005
        q_quiet = assess_audio_quality(quiet, sample_rate=16000)
        self.assertTrue(q_quiet.is_low_volume)
        self.assertIn("low_microphone_volume", q_quiet.defect_flags)

    def test_clipped_audio_detection(self) -> None:
        wav = self._voiced_bursts(amp=2.5)
        clipped = np.clip(wav, -1.0, 1.0).astype(np.float32)
        is_clip, ratio, count = detect_audio_clipping(clipped)
        self.assertTrue(is_clip)
        self.assertGreater(ratio, 0.01)
        self.assertGreater(count, 100)
        q = assess_audio_quality(clipped, sample_rate=16000)
        self.assertTrue(q.is_clipped)
        self.assertIn("audio_clipping", q.defect_flags)

    def test_short_and_corrupted_audio(self) -> None:
        short = np.sin(np.linspace(0, 10, 400)).astype(np.float32) * 0.1
        vec = extract_acoustic_vector(short, sample_rate=16000)
        self.assertEqual(vec.shape, (ACOUSTIC_FEATURE_DIM,))
        self.assertTrue(np.all(np.isfinite(vec)))

        nan_wav = np.array([np.nan, np.inf, 0.1, -0.1] * 200, dtype=np.float32)
        vec_nan = extract_acoustic_vector(nan_wav, sample_rate=16000)
        self.assertTrue(np.all(np.isfinite(vec_nan)))

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_file = Path(tmpdir) / "corrupt.wav"
            bad_file.write_bytes(b"NOT_A_WAV_HEADER" * 10)
            feats, meta = extract_acoustics_from_file(bad_file)
            self.assertIsNone(feats)
            self.assertFalse(meta.is_valid)
            self.assertEqual(meta.status, AudioLoadStatus.UNREADABLE_HEADER)

            good_file = Path(tmpdir) / "good.wav"
            write_wav(good_file, self._voiced_bursts(), sample_rate=16000)
            feats_ok, meta_ok = extract_acoustics_from_file(good_file)
            self.assertIsNotNone(feats_ok)
            self.assertTrue(meta_ok.is_valid)

    def test_enhancement_preserves_original_and_computes_preservation(self) -> None:
        rng = np.random.default_rng(11)
        clean = self._voiced_bursts(amp=0.25)
        noisy = np.clip(clean + rng.normal(0.0, 0.08, size=len(clean)).astype(np.float32), -0.99, 0.99)
        noisy_copy = noisy.copy()
        enhanced, meta = enhance_speech_waveform(noisy, sample_rate=16000, backend="wiener_dereverb")
        np.testing.assert_array_equal(noisy, noisy_copy)
        self.assertEqual(enhanced.shape, noisy.shape)
        self.assertTrue(np.all(np.isfinite(enhanced)))
        self.assertEqual(meta["backend"], "wiener_dereverb")
        pres = compute_acoustic_preservation(noisy, enhanced, sample_rate=16000)
        self.assertGreaterEqual(pres["prosody_preservation"], 0.0)
        self.assertLessEqual(pres["prosody_preservation"], 1.0)
        self.assertGreater(estimate_snr_db(clean, 16000), estimate_snr_db(noisy, 16000))


if __name__ == "__main__":
    unittest.main()
