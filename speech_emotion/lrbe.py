"""Learned Repair-Benefit Estimation (L-RBE) for the Speech Emotion Branch.

Implements:
1. Controlled corruption & repair pair generation (background conversations/babble,
   environmental noise, traffic noise, white noise, reverberation across SNRs)
   with strict utterance/dialogue-level split isolation before augmentation.
2. Deployment-safe pairwise feature extraction (zero ground-truth label dependency):
   - Original & enhanced SSL embeddings + representation drift (cosine, L2)
   - Original & enhanced 7-class probabilities + KL/JS divergence, confidence & entropy shifts
   - Pitch, F0 contour, energy contour, and prosody preservation
   - Audio quality & SNR changes
3. Mathematically justified offline-only repair-benefit target:
   - NLL improvement: B_NLL = (-log p_orig(y)) - (-log p_enh(y))
   - Emotion-preservation adjusted benefit & binary acceptance target (B > delta_min)
4. Estimator selection (LogisticRegression, HistGradientBoosting, MLP) + gating actions:
   - accept_repair (REPAIR), reject_repair / retain_original (RETAIN), reject_unreliable (DROP/ABSTAIN)
5. Full 7-arm ablation evaluation suite.
"""

from __future__ import annotations

import dataclasses
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from speech_emotion.enhancement import (
    assess_audio_quality,
    compute_acoustic_preservation,
    enhance_speech_waveform,
)
from speech_emotion.model.label_mapping import MELD_CLASS_NAMES, NUM_MELD_CLASSES
from speech_emotion.training.calibration import compute_calibration_metrics


LRBE_FEATURE_NAMES: Tuple[str, ...] = (
    # Quality & SNR features (orig vs enhanced)
    "orig_quality_score",
    "enh_quality_score",
    "delta_quality_score",
    "orig_snr_db",
    "enh_snr_db",
    "delta_snr_db",
    "orig_rms_db",
    "enh_rms_db",
    "orig_clipping_ratio",
    "orig_speech_ratio",
    "orig_reverb_proxy",
    "enh_reverb_proxy",
    # Acoustic & emotional prosody preservation features
    "pitch_preservation",
    "f0_variation_preservation",
    "voiced_ratio_preservation",
    "energy_contour_correlation",
    "energy_dynamic_preservation",
    "prosody_preservation",
    "spectral_tilt_delta_db",
    # Speech representation drift & classifier state features
    "embedding_cosine_distance",
    "embedding_l2_drift",
    "prob_js_divergence",
    "prob_l1_drift",
    "orig_confidence",
    "enh_confidence",
    "delta_confidence",
    "orig_entropy",
    "enh_entropy",
    "delta_entropy",
    "top1_changed",
)

ACOUSTIC_PRESERVATION_FEATURES = frozenset({
    "pitch_preservation",
    "f0_variation_preservation",
    "voiced_ratio_preservation",
    "energy_contour_correlation",
    "energy_dynamic_preservation",
    "prosody_preservation",
    "spectral_tilt_delta_db",
})

REPRESENTATION_DRIFT_FEATURES = frozenset({
    "embedding_cosine_distance",
    "embedding_l2_drift",
    "prob_js_divergence",
    "prob_l1_drift",
    "orig_confidence",
    "enh_confidence",
    "delta_confidence",
    "orig_entropy",
    "enh_entropy",
    "delta_entropy",
    "top1_changed",
})


def synthesize_noise_condition(
    n_samples: int,
    sample_rate: int,
    condition: str,
    rng: np.random.Generator,
    external_noise_pool: Optional[Sequence[np.ndarray]] = None,
) -> np.ndarray:
    """Generate controlled realistic noise or use disjoint external noise clip."""
    if external_noise_pool:
        clip = np.asarray(external_noise_pool[int(rng.integers(0, len(external_noise_pool)))], dtype=np.float32)
        if len(clip) >= n_samples:
            start = int(rng.integers(0, len(clip) - n_samples + 1)) if len(clip) > n_samples else 0
            return clip[start : start + n_samples]
        reps = int(math.ceil(n_samples / max(1, len(clip))))
        return np.tile(clip, reps)[:n_samples]

    white = rng.normal(0.0, 1.0, size=n_samples).astype(np.float32)
    if condition == "white_noise":
        noise = white
    elif condition == "traffic_noise":
        # Low-frequency rumble + mid-band road hum
        low = np.cumsum(white).astype(np.float32)
        low -= np.mean(low)
        low /= float(np.std(low) + 1e-8)
        t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)
        hum = 0.25 * np.sin(2.0 * np.pi * 110.0 * t) + 0.15 * np.sin(2.0 * np.pi * 220.0 * t)
        noise = 0.70 * low + 0.20 * white + hum.astype(np.float32)
    elif condition == "environmental_noise":
        # Pink-like 1/f ambient + occasional burst
        fft = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
        scale = 1.0 / np.sqrt(np.maximum(freqs, 20.0))
        pink = np.fft.irfft(fft * scale, n=n_samples).astype(np.float32)
        noise = pink / float(np.std(pink) + 1e-8)
    elif condition == "babble_conversation":
        # Multi-talker modulated speech-band noise (300-3400 Hz)
        t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)
        env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 3.5 * t) * np.cos(2.0 * np.pi * 1.7 * t)
        fft = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
        band = ((freqs >= 200.0) & (freqs <= 3800.0)).astype(np.float32)
        babble = np.fft.irfft(fft * band, n=n_samples).astype(np.float32) * env
        noise = babble / float(np.std(babble) + 1e-8)
    else:
        noise = white

    noise = noise - float(np.mean(noise))
    std = float(np.std(noise))
    return (noise / max(std, 1e-8)).astype(np.float32)


def apply_controlled_corruption(
    clean_waveform: np.ndarray,
    sample_rate: int,
    condition: str,
    snr_db: Optional[float],
    rng: np.random.Generator,
    external_noise_pool: Optional[Sequence[np.ndarray]] = None,
) -> np.ndarray:
    """Apply controlled additive noise or synthetic room reverberation."""
    wav = np.asarray(clean_waveform, dtype=np.float32).ravel().copy()
    if wav.size == 0 or condition == "clean":
        return wav

    if condition == "reverberation":
        # Exponentially decaying synthetic RIR (~0.35s-0.65s RT60)
        rt60 = float(rng.uniform(0.35, 0.70))
        rir_len = int(rt60 * sample_rate)
        t = np.arange(rir_len, dtype=np.float32) / float(sample_rate)
        rir = rng.normal(0.0, 1.0, size=rir_len).astype(np.float32) * np.exp(-6.9 * t / max(rt60, 0.1))
        rir[0] = 1.0
        rir /= float(np.sqrt(np.sum(rir ** 2)) + 1e-8)
        rev = np.convolve(wav, rir, mode="full")[: len(wav)].astype(np.float32)
        # Match RMS so reverberation doesn't distort gain artificially
        orig_rms = float(np.sqrt(np.mean(wav ** 2) + 1e-12))
        rev_rms = float(np.sqrt(np.mean(rev ** 2) + 1e-12))
        return np.clip(rev * (orig_rms / rev_rms), -0.99, 0.99).astype(np.float32)

    noise = synthesize_noise_condition(len(wav), sample_rate, condition, rng, external_noise_pool)
    sig_rms = float(np.sqrt(np.mean(wav ** 2) + 1e-12))
    target_snr = float(snr_db if snr_db is not None else 10.0)
    noise_rms = sig_rms / (10.0 ** (target_snr / 20.0))
    scaled_noise = noise * (noise_rms / float(np.sqrt(np.mean(noise ** 2) + 1e-12)))
    return np.clip(wav + scaled_noise, -0.99, 0.99).astype(np.float32)


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p_c = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    q_c = np.clip(np.asarray(q, dtype=np.float64), 1e-12, 1.0)
    p_c /= np.sum(p_c)
    q_c /= np.sum(q_c)
    m = 0.5 * (p_c + q_c)
    kl_pm = float(np.sum(p_c * np.log2(p_c / m)))
    kl_qm = float(np.sum(q_c * np.log2(q_c / m)))
    return float(np.clip(0.5 * (kl_pm + kl_qm), 0.0, 1.0))


def extract_lrbe_pair_features(
    orig_waveform: np.ndarray,
    enh_waveform: np.ndarray,
    orig_probs: np.ndarray,
    enh_probs: np.ndarray,
    orig_embedding: np.ndarray,
    enh_embedding: np.ndarray,
    sample_rate: int = 16000,
    q_orig: Optional[Any] = None,
    q_enh: Optional[Any] = None,
    orig_ac: Optional[Dict[str, float]] = None,
    enh_ac: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Extract deployment-safe L-RBE feature vector from original & enhanced branches (zero label use)."""
    q_orig = q_orig if q_orig is not None else assess_audio_quality(orig_waveform, sample_rate=sample_rate)
    q_enh = q_enh if q_enh is not None else assess_audio_quality(enh_waveform, sample_rate=sample_rate)
    pres = compute_acoustic_preservation(
        orig_waveform,
        enh_waveform,
        sample_rate=sample_rate,
        precomputed_orig_ac=orig_ac,
        precomputed_enh_ac=enh_ac,
    )

    e1 = np.asarray(orig_embedding, dtype=np.float64).ravel()
    e2 = np.asarray(enh_embedding, dtype=np.float64).ravel()
    n1 = float(np.linalg.norm(e1))
    n2 = float(np.linalg.norm(e2))
    if n1 > 1e-8 and n2 > 1e-8:
        cos_sim = float(np.clip(np.dot(e1, e2) / (n1 * n2), -1.0, 1.0))
        cos_dist = 1.0 - cos_sim
        l2_drift = float(np.linalg.norm((e1 / n1) - (e2 / n2)))
    else:
        cos_dist = 0.0
        l2_drift = 0.0

    p1 = np.clip(np.asarray(orig_probs, dtype=np.float64).ravel(), 1e-12, 1.0)
    p2 = np.clip(np.asarray(enh_probs, dtype=np.float64).ravel(), 1e-12, 1.0)
    p1 /= np.sum(p1)
    p2 /= np.sum(p2)

    conf1 = float(np.max(p1))
    conf2 = float(np.max(p2))
    ent1 = float(-np.sum(p1 * np.log(p1)))
    ent2 = float(-np.sum(p2 * np.log(p2)))
    jsd = _js_divergence(p1, p2)
    l1_drift = float(np.sum(np.abs(p1 - p2)))
    top1_changed = 1.0 if int(np.argmax(p1)) != int(np.argmax(p2)) else 0.0

    feats: Dict[str, float] = {
        "orig_quality_score": float(q_orig.audio_quality_score),
        "enh_quality_score": float(q_enh.audio_quality_score),
        "delta_quality_score": float(q_enh.audio_quality_score - q_orig.audio_quality_score),
        "orig_snr_db": float(q_orig.estimated_snr_db),
        "enh_snr_db": float(q_enh.estimated_snr_db),
        "delta_snr_db": float(q_enh.estimated_snr_db - q_orig.estimated_snr_db),
        "orig_rms_db": float(q_orig.audio_rms_db),
        "enh_rms_db": float(q_enh.audio_rms_db),
        "orig_clipping_ratio": float(q_orig.clipping_ratio),
        "orig_speech_ratio": float(q_orig.speech_ratio),
        "orig_reverb_proxy": float(q_orig.reverb_proxy),
        "enh_reverb_proxy": float(q_enh.reverb_proxy),
        "pitch_preservation": float(pres["pitch_preservation"]),
        "f0_variation_preservation": float(pres["f0_variation_preservation"]),
        "voiced_ratio_preservation": float(pres["voiced_ratio_preservation"]),
        "energy_contour_correlation": float(pres["energy_contour_correlation"]),
        "energy_dynamic_preservation": float(pres["energy_dynamic_preservation"]),
        "prosody_preservation": float(pres["prosody_preservation"]),
        "spectral_tilt_delta_db": float(pres["spectral_tilt_delta_db"]),
        "embedding_cosine_distance": float(cos_dist),
        "embedding_l2_drift": float(l2_drift),
        "prob_js_divergence": float(jsd),
        "prob_l1_drift": float(l1_drift),
        "orig_confidence": float(conf1),
        "enh_confidence": float(conf2),
        "delta_confidence": float(conf2 - conf1),
        "orig_entropy": float(ent1),
        "enh_entropy": float(ent2),
        "delta_entropy": float(ent2 - ent1),
        "top1_changed": float(top1_changed),
    }
    for k, v in feats.items():
        if not math.isfinite(v):
            feats[k] = 0.0
    return feats


def features_dict_to_vector(feats: Dict[str, float], feature_names: Sequence[str] = LRBE_FEATURE_NAMES) -> np.ndarray:
    vec = np.array([float(feats.get(name, 0.0)) for name in feature_names], dtype=np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def compute_repair_benefit_target(
    orig_probs: np.ndarray,
    enh_probs: np.ndarray,
    true_label_idx: int,
    prosody_preservation: float,
    alpha_preserve: float = 0.10,
    delta_min: float = 0.02,
) -> Tuple[float, int]:
    """Compute offline-only ground-truth repair-benefit target.

    B = NLL_orig - NLL_enh - alpha_preserve * (1 - prosody_preservation)
    Positive B means enhancement reduced true-class cross-entropy loss while respecting
    emotional prosody preservation. Ground-truth labels are strictly offline-only.
    """
    p1 = float(np.clip(orig_probs[true_label_idx], 1e-7, 1.0))
    p2 = float(np.clip(enh_probs[true_label_idx], 1e-7, 1.0))
    nll_gain = math.log(p2) - math.log(p1)  # == (-log p1) - (-log p2)
    preserve_penalty = float(alpha_preserve) * max(0.0, 1.0 - float(prosody_preservation))
    benefit = float(np.clip(nll_gain - preserve_penalty, -3.0, 3.0))
    is_beneficial = 1 if (nll_gain > delta_min and benefit > 0.0) else 0
    return benefit, is_beneficial


class LRBERepairEstimator:
    """Trained speech repair-benefit estimator + action selector (REPAIR/RETAIN/DROP)."""

    def __init__(
        self,
        feature_names: Sequence[str] = LRBE_FEATURE_NAMES,
        accept_threshold: float = 0.50,
        min_quality_floor: float = 0.12,
        max_entropy_floor: float = 1.92,
        min_benefit_margin: Optional[float] = None,
    ) -> None:
        self.feature_names = tuple(feature_names)
        self.accept_threshold = float(accept_threshold)
        self.min_quality_floor = float(min_quality_floor)
        self.max_entropy_floor = float(max_entropy_floor)
        self.min_benefit_margin: Optional[float] = (
            None if min_benefit_margin is None else float(min_benefit_margin)
        )
        self.classifier: Any = None
        self.regressor: Any = None
        self.model_name: str = "unfitted"
        self.metadata: Dict[str, Any] = {}

    def predict_accept_mask(self, X: np.ndarray) -> np.ndarray:
        """Vectorized repair-acceptance mask matching `decide()` thresholding."""
        if self.classifier is None or self.regressor is None:
            raise RuntimeError("LRBERepairEstimator is not fitted.")
        p_accept = self.classifier.predict_proba(X)[:, 1]
        mask = p_accept >= self.accept_threshold
        if getattr(self, "min_benefit_margin", None) is not None:
            benefit_est = self.regressor.predict(X)
            mask = mask & (benefit_est >= float(self.min_benefit_margin))
        return mask

    def fit_and_select_cost_sensitive(
        self,
        X_train: np.ndarray,
        y_bin_train: np.ndarray,
        y_reg_train: np.ndarray,
        X_val: np.ndarray,
        y_bin_val: np.ndarray,
        y_reg_val: np.ndarray,
        orig_probs_val: np.ndarray,
        enh_probs_val: np.ndarray,
        y_emo_val: np.ndarray,
        *,
        max_harmful_rate: float = 0.05,
        harmful_penalty: float = 0.85,
        random_state: int = 42,
    ) -> Dict[str, Any]:
        """Select estimator + dual (p_accept, benefit_est) gate optimizing NLL & net utility under safety cap."""
        cls_candidates = {
            "logreg": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=random_state)),
            ]),
            "hist_gb": HistGradientBoostingClassifier(
                max_depth=4, learning_rate=0.05, max_iter=120, min_samples_leaf=20, random_state=random_state
            ),
            "mlp": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.01, max_iter=300, early_stopping=True, random_state=random_state)),
            ]),
        }
        reg_candidates = {
            "logreg": Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=10.0))]),
            "hist_gb": HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=120, min_samples_leaf=20, random_state=random_state),
            "mlp": Pipeline([("scaler", StandardScaler()), ("reg", MLPRegressor(hidden_layer_sizes=(64, 32), alpha=0.01, max_iter=300, early_stopping=True, random_state=random_state))]),
        }

        n_val = len(y_emo_val)
        orig_nll_val = -np.log(np.clip(orig_probs_val[np.arange(n_val), y_emo_val], 1e-7, 1.0))
        enh_nll_val = -np.log(np.clip(enh_probs_val[np.arange(n_val), y_emo_val], 1e-7, 1.0))
        orig_ok = np.argmax(orig_probs_val, axis=1) == y_emo_val
        enh_ok = np.argmax(enh_probs_val, axis=1) == y_emo_val
        harmful_val = (enh_nll_val > orig_nll_val + 0.05) | (orig_ok & (~enh_ok))
        beneficial_val = (y_bin_val == 1) & (~harmful_val)
        base_nll = compute_calibration_metrics(y_emo_val, orig_probs_val, num_classes=NUM_MELD_CLASSES)["nll"]

        results: Dict[str, Any] = {}
        best_score = float("inf")
        best_name: Optional[str] = None
        best_thr = 0.50
        best_margin = 0.0

        for name, clf in cls_candidates.items():
            clf.fit(X_train, y_bin_train)
            reg = reg_candidates[name]
            reg.fit(X_train, y_reg_train)
            p_accept = clf.predict_proba(X_val)[:, 1]
            pred_reg = reg.predict(X_val)
            auc = float(roc_auc_score(y_bin_val, p_accept)) if len(np.unique(y_bin_val)) > 1 else 0.5

            cand_best_score = float("inf")
            cand_thr = 0.50
            cand_margin = 0.0
            cand_stats: Dict[str, Any] = {}

            for thr in np.linspace(0.42, 0.80, 20):
                for margin in (-0.05, 0.0, 0.03, 0.06, 0.10):
                    accept = (p_accept >= thr) & (pred_reg >= margin)
                    if int(np.sum(accept)) < max(3, int(0.015 * n_val)):
                        continue
                    chosen = np.where(accept[:, None], enh_probs_val, orig_probs_val)
                    nll = compute_calibration_metrics(y_emo_val, chosen, num_classes=NUM_MELD_CLASSES)["nll"]
                    harm_rate = float(np.mean(accept & harmful_val))
                    ben_cnt = int(np.sum(accept & beneficial_val))
                    harm_cnt = int(np.sum(accept & harmful_val))
                    if harm_rate > max_harmful_rate:
                        continue
                    if ben_cnt < harm_cnt:
                        continue
                    # Risk-adjusted validation objective: NLL + safety penalty for harmful flips
                    obj = (nll - base_nll) + harmful_penalty * harm_rate
                    if obj < cand_best_score:
                        cand_best_score = obj
                        cand_thr = float(thr)
                        cand_margin = float(margin)
                        preds = np.argmax(chosen, axis=1)
                        cand_stats = {
                            "val_downstream_nll": round(float(nll), 5),
                            "val_downstream_acc": round(float(accuracy_score(y_emo_val, preds)), 4),
                            "val_downstream_macro_f1": round(float(f1_score(y_emo_val, preds, labels=list(range(NUM_MELD_CLASSES)), average="macro", zero_division=0)), 4),
                            "val_accept_rate": round(float(np.mean(accept)), 4),
                            "val_harmful_rate": round(harm_rate, 4),
                            "val_net_utility": int(ben_cnt - harm_cnt),
                        }

            if not cand_stats:
                # Safe fallback: select highest precision tail preserving zero net harm
                cand_thr = 0.65
                cand_margin = 0.03
                accept = (p_accept >= cand_thr) & (pred_reg >= cand_margin)
                chosen = np.where(accept[:, None], enh_probs_val, orig_probs_val)
                nll = compute_calibration_metrics(y_emo_val, chosen, num_classes=NUM_MELD_CLASSES)["nll"]
                harm_rate = float(np.mean(accept & harmful_val))
                cand_best_score = (nll - base_nll) + harmful_penalty * harm_rate
                preds = np.argmax(chosen, axis=1)
                cand_stats = {
                    "val_downstream_nll": round(float(nll), 5),
                    "val_downstream_acc": round(float(accuracy_score(y_emo_val, preds)), 4),
                    "val_downstream_macro_f1": round(float(f1_score(y_emo_val, preds, labels=list(range(NUM_MELD_CLASSES)), average="macro", zero_division=0)), 4),
                    "val_accept_rate": round(float(np.mean(accept)), 4),
                    "val_harmful_rate": round(harm_rate, 4),
                    "val_net_utility": int(np.sum(accept & beneficial_val) - np.sum(accept & harmful_val)),
                }

            results[name] = {
                "val_roc_auc": round(auc, 4),
                "best_threshold": round(cand_thr, 4),
                "best_benefit_margin": round(cand_margin, 4),
                "val_reg_rmse": round(float(np.sqrt(np.mean((pred_reg - y_reg_val) ** 2))), 4),
                **cand_stats,
            }
            if cand_best_score < best_score:
                best_score = cand_best_score
                best_name = name
                best_thr = cand_thr
                best_margin = cand_margin
                self.classifier = clf
                self.regressor = reg

        assert best_name is not None
        self.model_name = best_name
        self.accept_threshold = best_thr
        self.min_benefit_margin = best_margin
        self.metadata = {
            "selection_mode": "cost_sensitive_dual_gate",
            "max_harmful_rate_constraint": max_harmful_rate,
            "candidates": results,
            "selected": best_name,
            "selected_threshold": best_thr,
            "selected_benefit_margin": best_margin,
        }
        return self.metadata

    def fit_and_select(
        self,
        X_train: np.ndarray,
        y_bin_train: np.ndarray,
        y_reg_train: np.ndarray,
        X_val: np.ndarray,
        y_bin_val: np.ndarray,
        y_reg_val: np.ndarray,
        orig_probs_val: np.ndarray,
        enh_probs_val: np.ndarray,
        y_emo_val: np.ndarray,
        random_state: int = 42,
    ) -> Dict[str, Any]:
        """Train LogReg, HistGB, and MLP candidates; pick best on validation set."""
        cls_candidates = {
            "logreg": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=random_state)),
            ]),
            "hist_gb": HistGradientBoostingClassifier(
                max_depth=4, learning_rate=0.05, max_iter=120, min_samples_leaf=20, random_state=random_state
            ),
            "mlp": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.01, max_iter=300, early_stopping=True, random_state=random_state)),
            ]),
        }
        reg_candidates = {
            "logreg": Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=10.0))]),
            "hist_gb": HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=120, min_samples_leaf=20, random_state=random_state),
            "mlp": Pipeline([("scaler", StandardScaler()), ("reg", MLPRegressor(hidden_layer_sizes=(64, 32), alpha=0.01, max_iter=300, early_stopping=True, random_state=random_state))]),
        }

        results: Dict[str, Any] = {}
        best_name = None
        best_val_nll = float("inf")
        best_thr = 0.50

        for name, clf in cls_candidates.items():
            clf.fit(X_train, y_bin_train)
            reg = reg_candidates[name]
            reg.fit(X_train, y_reg_train)

            p_accept = clf.predict_proba(X_val)[:, 1]
            pred_reg = reg.predict(X_val)
            auc = float(roc_auc_score(y_bin_val, p_accept)) if len(np.unique(y_bin_val)) > 1 else 0.5

            # Tune acceptance threshold on validation set to minimize downstream SER NLL
            cand_thr = 0.50
            cand_best_nll = float("inf")
            for thr in np.linspace(0.35, 0.70, 15):
                accept = p_accept >= thr
                chosen = np.where(accept[:, None], enh_probs_val, orig_probs_val)
                nll = compute_calibration_metrics(y_emo_val, chosen, num_classes=NUM_MELD_CLASSES)["nll"]
                if nll < cand_best_nll:
                    cand_best_nll = nll
                    cand_thr = float(thr)

            accept = p_accept >= cand_thr
            chosen = np.where(accept[:, None], enh_probs_val, orig_probs_val)
            ser_pred = np.argmax(chosen, axis=1)
            ser_acc = float(accuracy_score(y_emo_val, ser_pred))
            ser_mf1 = float(f1_score(y_emo_val, ser_pred, labels=list(range(NUM_MELD_CLASSES)), average="macro", zero_division=0))

            results[name] = {
                "val_roc_auc": round(auc, 4),
                "best_threshold": round(cand_thr, 4),
                "val_downstream_nll": round(cand_best_nll, 5),
                "val_downstream_acc": round(ser_acc, 4),
                "val_downstream_macro_f1": round(ser_mf1, 4),
                "val_reg_rmse": round(float(np.sqrt(np.mean((pred_reg - y_reg_val) ** 2))), 4),
                "accept_rate": round(float(np.mean(accept)), 4),
            }
            if cand_best_nll < best_val_nll:
                best_val_nll = cand_best_nll
                best_name = name
                best_thr = cand_thr
                self.classifier = clf
                self.regressor = reg

        assert best_name is not None
        self.model_name = best_name
        self.accept_threshold = best_thr
        self.metadata = {"candidates": results, "selected": best_name, "selected_threshold": best_thr}
        return self.metadata

    def decide(self, feats: Dict[str, float]) -> Dict[str, Any]:
        """Return repair_benefit_estimate, accept_probability, repair_decision, and action."""
        if self.classifier is None or self.regressor is None:
            raise RuntimeError("LRBERepairEstimator is not fitted.")
        x = features_dict_to_vector(feats, self.feature_names).reshape(1, -1)
        p_accept = float(self.classifier.predict_proba(x)[0, 1])
        benefit_est = float(self.regressor.predict(x)[0])

        q_orig = float(feats.get("orig_quality_score", 1.0))
        q_enh = float(feats.get("enh_quality_score", 1.0))
        ent_orig = float(feats.get("orig_entropy", 0.0))
        ent_enh = float(feats.get("enh_entropy", 0.0))

        min_margin = getattr(self, "min_benefit_margin", None)
        accept_repair = bool(
            (p_accept >= self.accept_threshold)
            and (min_margin is None or benefit_est >= float(min_margin))
        )
        chosen_q = q_enh if accept_repair else q_orig
        chosen_ent = ent_enh if accept_repair else ent_orig

        if chosen_q < self.min_quality_floor and chosen_ent > self.max_entropy_floor:
            return {
                "repair_benefit_estimate": round(benefit_est, 5),
                "repair_accept_probability": round(p_accept, 5),
                "repair_decision": "dropped",
                "recommended_action": "DROP",
                "use_enhanced": False,
                "reason": "Both original and enhanced speech fail minimum quality and entropy gates.",
            }
        if accept_repair:
            return {
                "repair_benefit_estimate": round(benefit_est, 5),
                "repair_accept_probability": round(p_accept, 5),
                "repair_decision": "accepted_repair",
                "recommended_action": "REPAIR",
                "use_enhanced": True,
                "reason": f"L-RBE accepted enhancement (p_accept={p_accept:.3f} >= {self.accept_threshold:.3f}, est_gain={benefit_est:+.3f}).",
            }
        return {
            "repair_benefit_estimate": round(benefit_est, 5),
            "repair_accept_probability": round(p_accept, 5),
            "repair_decision": "rejected_repair",
            "recommended_action": "RETAIN",
            "use_enhanced": False,
            "reason": f"L-RBE retained original speech (p_accept={p_accept:.3f} < {self.accept_threshold:.3f}, est_gain={benefit_est:+.3f}).",
        }

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "feature_names": self.feature_names,
            "accept_threshold": self.accept_threshold,
            "min_quality_floor": self.min_quality_floor,
            "max_entropy_floor": self.max_entropy_floor,
            "min_benefit_margin": self.min_benefit_margin,
            "classifier": self.classifier,
            "regressor": self.regressor,
            "model_name": self.model_name,
            "metadata": self.metadata,
        }, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "LRBERepairEstimator":
        data = joblib.load(path)
        obj = cls(
            feature_names=data["feature_names"],
            accept_threshold=data["accept_threshold"],
            min_quality_floor=data["min_quality_floor"],
            max_entropy_floor=data["max_entropy_floor"],
            min_benefit_margin=data.get("min_benefit_margin"),
        )
        obj.classifier = data["classifier"]
        obj.regressor = data["regressor"]
        obj.model_name = data["model_name"]
        obj.metadata = data.get("metadata", {})
        return obj


def evaluate_lrbe_arms(
    X_test: np.ndarray,
    feats_test: Sequence[Dict[str, float]],
    orig_probs: np.ndarray,
    enh_probs: np.ndarray,
    y_emo: np.ndarray,
    full_estimator: LRBERepairEstimator,
    X_train: np.ndarray,
    y_bin_train: np.ndarray,
    y_reg_train: np.ndarray,
    X_val: np.ndarray,
    y_bin_val: np.ndarray,
    y_reg_val: np.ndarray,
    orig_probs_val: np.ndarray,
    enh_probs_val: np.ndarray,
    y_emo_val: np.ndarray,
    snr_threshold: float = 12.0,
) -> Dict[str, Any]:
    """Run all 7 required L-RBE comparison and ablation arms on identical test variants."""
    n = len(y_emo)
    orig_nll_vec = -np.log(np.clip(orig_probs[np.arange(n), y_emo], 1e-7, 1.0))
    enh_nll_vec = -np.log(np.clip(enh_probs[np.arange(n), y_emo], 1e-7, 1.0))
    # Harmful repair: enhancement actually increases NLL (>0.05) OR flips a correct orig pred to wrong
    orig_ok = np.argmax(orig_probs, axis=1) == y_emo
    enh_ok = np.argmax(enh_probs, axis=1) == y_emo
    harmful_mask = (enh_nll_vec > orig_nll_vec + 0.05) | (orig_ok & (~enh_ok))

    def _score_arm(name: str, accept_mask: np.ndarray, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        chosen = np.where(accept_mask[:, None], enh_probs, orig_probs)
        preds = np.argmax(chosen, axis=1)
        cal_m = compute_calibration_metrics(y_emo, chosen, num_classes=NUM_MELD_CLASSES)
        out = {
            "arm": name,
            "samples": int(n),
            "accuracy": round(float(accuracy_score(y_emo, preds)), 4),
            "macro_f1": round(float(f1_score(y_emo, preds, labels=list(range(NUM_MELD_CLASSES)), average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(y_emo, preds, labels=list(range(NUM_MELD_CLASSES)), average="weighted", zero_division=0)), 4),
            "nll": cal_m["nll"],
            "brier": cal_m["brier"],
            "ece_15": cal_m["ece_15"],
            "repair_acceptance_rate": round(float(np.mean(accept_mask)), 4),
            "harmful_repair_rate": round(float(np.mean(accept_mask & harmful_mask)), 4),
        }
        if extra:
            out.update(extra)
        return out

    arms: List[Dict[str, Any]] = []

    # 1. No enhancement
    arms.append(_score_arm("1_no_enhancement", np.zeros(n, dtype=bool)))
    # 2. Always enhance
    arms.append(_score_arm("2_always_enhance", np.ones(n, dtype=bool)))
    # 3. Conventional audio-quality-based enhancement (enhance if SNR < snr_threshold)
    qual_mask = np.array([float(f.get("orig_snr_db", 20.0)) < snr_threshold for f in feats_test], dtype=bool)
    arms.append(_score_arm("3_conventional_quality_selection", qual_mask, {"snr_threshold_db": snr_threshold}))
    # 4. Entropy-based enhancement acceptance
    ent_mask = np.array([float(f.get("enh_entropy", 1.0)) < float(f.get("orig_entropy", 1.0)) - 0.02 for f in feats_test], dtype=bool)
    arms.append(_score_arm("4_entropy_based_selection", ent_mask))
    # 5. Full L-RBE
    arms.append(_score_arm("5_full_lrbe", full_estimator.predict_accept_mask(X_test), {"estimator": full_estimator.model_name}))

    # 6. L-RBE without acoustic preservation features
    keep_no_ac = [i for i, nm in enumerate(full_estimator.feature_names) if nm not in ACOUSTIC_PRESERVATION_FEATURES]
    est_no_ac = LRBERepairEstimator(feature_names=[full_estimator.feature_names[i] for i in keep_no_ac])
    est_no_ac.fit_and_select(
        X_train[:, keep_no_ac], y_bin_train, y_reg_train,
        X_val[:, keep_no_ac], y_bin_val, y_reg_val, orig_probs_val, enh_probs_val, y_emo_val,
    )
    p_no_ac = est_no_ac.classifier.predict_proba(X_test[:, keep_no_ac])[:, 1]
    arms.append(_score_arm("6_lrbe_no_acoustic_preservation", p_no_ac >= est_no_ac.accept_threshold))

    # 7. L-RBE without representation drift features
    keep_no_rep = [i for i, nm in enumerate(full_estimator.feature_names) if nm not in REPRESENTATION_DRIFT_FEATURES]
    est_no_rep = LRBERepairEstimator(feature_names=[full_estimator.feature_names[i] for i in keep_no_rep])
    est_no_rep.fit_and_select(
        X_train[:, keep_no_rep], y_bin_train, y_reg_train,
        X_val[:, keep_no_rep], y_bin_val, y_reg_val, orig_probs_val, enh_probs_val, y_emo_val,
    )
    p_no_rep = est_no_rep.classifier.predict_proba(X_test[:, keep_no_rep])[:, 1]
    arms.append(_score_arm("7_lrbe_no_representation_drift", p_no_rep >= est_no_rep.accept_threshold))

    return {"arms": arms}
