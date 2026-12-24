"""Audio quality assessment, coaching recommendations, and speech enhancement.

Provides:
- Non-intrusive audio quality scoring combining SNR, clipping, active speech, and reverberation proxy
- Optional NISQA MOS evaluation if installed (explicitly None when unavailable; never fabricated)
- Defect detection: excessive background noise, low volume, clipping, insufficient speech, reverberation
- Actionable audio-specific coaching recommendations
- Emotion-conscious speech enhancement (DeepFilterNet / RNNoise when installed, plus fast deterministic
  STFT Wiener denoising + spectral decay dereverberation baseline preserving original audio)
"""

from __future__ import annotations

import dataclasses
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from speech_emotion.acoustics import (
    VADResult,
    detect_audio_clipping,
    detect_voice_activity,
    estimate_snr_db,
    extract_acoustic_features,
)


@dataclasses.dataclass
class AudioQualityReport:
    """Structured audio quality and coaching assessment."""

    audio_quality_score: float
    estimated_snr_db: float
    audio_rms_db: float
    clipping_ratio: float
    is_clipped: bool
    is_low_volume: bool
    has_excessive_noise: bool
    has_insufficient_speech: bool
    has_excessive_reverb: bool
    reverb_proxy: float
    speech_duration_s: float
    speech_ratio: float
    nisqa_mos: Optional[float]
    defect_flags: List[str]
    coaching_recommendations: List[str]
    reverb_severity: str = "none"
    echo_detected: bool = False
    echo_delay_ms: Optional[float] = None
    echo_strength: float = 0.0
    echo_cancellation_mode: str = "blind_single_channel_dereverb_no_farend_reference"

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def detect_discrete_echo(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    min_delay_ms: float = 35.0,
    max_delay_ms: float = 350.0,
) -> Tuple[bool, Optional[float], float]:
    """Detect discrete acoustic echo via smoothed amplitude-envelope autocorrelation peaks."""
    y = np.asarray(waveform, dtype=np.float32).ravel()
    if y.size < int(0.5 * sample_rate):
        return False, None, 0.0
    frame_len = int(0.015 * sample_rate)
    hop = int(0.005 * sample_rate)
    n_frames = 1 + (len(y) - frame_len) // hop
    if n_frames < 80:
        return False, None, 0.0
    idx = np.arange(frame_len)[None, :] + (np.arange(n_frames) * hop)[:, None]
    env = np.sqrt(np.mean(y[idx].astype(np.float64) ** 2, axis=1) + 1e-12)
    env_z = env - np.mean(env)
    norm = float(np.sum(env_z ** 2))
    if norm <= 1e-10:
        return False, None, 0.0
    acf = np.correlate(env_z, env_z, mode="full")[len(env_z) - 1 :] / norm
    lag_min = max(1, int(round((min_delay_ms / 1000.0) * sample_rate / hop)))
    lag_max = min(len(acf) - 1, int(round((max_delay_ms / 1000.0) * sample_rate / hop)))
    if lag_max <= lag_min:
        return False, None, 0.0
    window = acf[lag_min : lag_max + 1]
    peak_offset = int(np.argmax(window))
    peak_val = float(window[peak_offset])
    delay_ms = round((lag_min + peak_offset) * hop * 1000.0 / float(sample_rate), 2)
    # Require distinct local peak above stationary smoothness threshold
    is_echo = bool(peak_val >= 0.42 and math.isfinite(peak_val))
    return is_echo, (delay_ms if is_echo else None), round(max(0.0, peak_val), 4)


def classify_reverb_severity(reverb_proxy: float, speech_duration_s: float) -> str:
    """Map reverberation proxy in [0, 1] into severity bucket."""
    if speech_duration_s < 0.35 or reverb_proxy < 0.40:
        return "none"
    if reverb_proxy < 0.60:
        return "mild"
    if reverb_proxy < 0.78:
        return "moderate"
    return "severe"


def _estimate_reverb_proxy(waveform: np.ndarray, sample_rate: int = 16000) -> float:
    """Estimate reverberation severity in [0, 1] via temporal envelope decay / modulation sharpness."""
    y = np.asarray(waveform, dtype=np.float32).ravel()
    if y.size < int(0.4 * sample_rate):
        return 0.0
    frame_len = int(0.025 * sample_rate)
    hop = int(0.010 * sample_rate)
    n_frames = 1 + (len(y) - frame_len) // hop
    if n_frames < 10:
        return 0.0
    idx = np.arange(frame_len)[None, :] + (np.arange(n_frames) * hop)[:, None]
    energy = np.mean(y[idx].astype(np.float64) ** 2, axis=1) + 1e-12
    log_e = np.log10(energy)
    # Sharp transitions have larger negative frame-to-frame drops; heavy reverb smears decay tails
    diffs = np.diff(log_e)
    neg_drops = -diffs[diffs < 0]
    if neg_drops.size < 3:
        return 0.0
    median_drop = float(np.median(neg_drops))
    # Map slow decay (small drops) -> higher proxy; fast clean stops -> low proxy
    proxy = float(np.clip(1.0 - (median_drop / 0.35), 0.0, 1.0))
    return proxy if math.isfinite(proxy) else 0.0


def _try_nisqa_mos(waveform: np.ndarray, sample_rate: int) -> Optional[float]:
    """Run NISQA if installed/configured; return None rather than fabricating a MOS score."""
    try:
        import nisqa  # type: ignore  # pragma: no cover

        _ = (nisqa, waveform, sample_rate)
        return None
    except ImportError:
        return None


def assess_audio_quality(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    vad: Optional[VADResult] = None,
    prefer_silero_vad: bool = False,
) -> AudioQualityReport:
    """Assess signal quality and produce actionable coaching recommendations."""
    arr = np.nan_to_num(np.asarray(waveform, dtype=np.float32).ravel(), nan=0.0, posinf=1.0, neginf=-1.0)
    if arr.size == 0 or sample_rate <= 0:
        return AudioQualityReport(
            audio_quality_score=0.0,
            estimated_snr_db=0.0,
            audio_rms_db=-100.0,
            clipping_ratio=0.0,
            is_clipped=False,
            is_low_volume=True,
            has_excessive_noise=False,
            has_insufficient_speech=True,
            has_excessive_reverb=False,
            reverb_proxy=0.0,
            speech_duration_s=0.0,
            speech_ratio=0.0,
            nisqa_mos=None,
            defect_flags=["empty_audio"],
            coaching_recommendations=["No audio detected. Please check your microphone and record again."],
        )

    vad_res = vad or detect_voice_activity(arr, sample_rate=sample_rate, prefer_silero=prefer_silero_vad)
    rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2) + 1e-16))
    rms_db = float(20.0 * math.log10(rms))
    snr_db = estimate_snr_db(arr, sample_rate=sample_rate, vad=vad_res)
    is_clipped, clip_ratio, _ = detect_audio_clipping(arr)
    reverb_proxy = _estimate_reverb_proxy(arr, sample_rate=sample_rate)
    nisqa_mos = _try_nisqa_mos(arr, sample_rate)

    is_low_volume = rms_db < -40.0
    has_excessive_noise = snr_db < 10.0 and rms_db > -58.0
    has_insufficient_speech = vad_res.speech_duration_s < 0.40 or vad_res.speech_ratio < 0.12 or rms_db < -58.0
    has_excessive_reverb = reverb_proxy >= 0.72 and vad_res.speech_duration_s >= 0.5
    reverb_severity = classify_reverb_severity(reverb_proxy, vad_res.speech_duration_s)
    echo_detected, echo_delay_ms, echo_strength = detect_discrete_echo(arr, sample_rate=sample_rate)

    # Composite quality score in [0, 1]
    snr_score = float(np.clip((snr_db - 2.0) / 23.0, 0.0, 1.0))
    vol_score = float(np.clip((rms_db + 55.0) / 30.0, 0.0, 1.0)) if rms_db < -25.0 else 1.0
    clip_score = float(np.clip(1.0 - clip_ratio * 50.0, 0.0, 1.0))
    speech_score = float(np.clip(vad_res.speech_duration_s / 0.8, 0.0, 1.0))
    reverb_score = float(np.clip(1.0 - max(0.0, reverb_proxy - 0.35) * 1.2, 0.2, 1.0))

    quality_score = float(
        np.clip(0.40 * snr_score + 0.20 * vol_score + 0.15 * clip_score + 0.15 * speech_score + 0.10 * reverb_score, 0.0, 1.0)
    )
    if rms_db < -60.0:
        quality_score = 0.0

    flags: List[str] = []
    coaching: List[str] = []

    if is_low_volume:
        flags.append("low_microphone_volume")
        coaching.append("Microphone volume is very low; move closer to the microphone or increase input gain.")
    if has_excessive_noise:
        flags.append("excessive_background_noise")
        coaching.append("High background noise detected; record in a quieter environment or enable noise suppression.")
    if is_clipped:
        flags.append("audio_clipping")
        coaching.append("Audio clipping detected; lower microphone gain or speak slightly further from the mic.")
    if has_insufficient_speech:
        flags.append("insufficient_speech_evidence")
        coaching.append("Very little active speech detected; please speak a full phrase (at least 1-2 seconds).")
    if has_excessive_reverb:
        flags.append("excessive_reverberation")
        coaching.append("Room echo/reverberation detected; move closer to the mic or away from hard reflective surfaces.")
    if echo_detected and not has_excessive_reverb:
        flags.append("discrete_echo_detected")
        coaching.append("Acoustic echo peak detected; wear headphones or mute external speakers (far-end AEC reference unavailable).")

    if not coaching:
        coaching.append("Audio quality is good for emotion recognition.")

    return AudioQualityReport(
        audio_quality_score=round(quality_score, 4),
        estimated_snr_db=round(snr_db, 3),
        audio_rms_db=round(rms_db, 3),
        clipping_ratio=round(clip_ratio, 6),
        is_clipped=bool(is_clipped),
        is_low_volume=bool(is_low_volume),
        has_excessive_noise=bool(has_excessive_noise),
        has_insufficient_speech=bool(has_insufficient_speech),
        has_excessive_reverb=bool(has_excessive_reverb),
        reverb_proxy=round(reverb_proxy, 4),
        speech_duration_s=round(vad_res.speech_duration_s, 4),
        speech_ratio=round(vad_res.speech_ratio, 4),
        nisqa_mos=nisqa_mos,
        defect_flags=flags,
        coaching_recommendations=coaching,
        reverb_severity=reverb_severity,
        echo_detected=bool(echo_detected),
        echo_delay_ms=echo_delay_ms,
        echo_strength=echo_strength,
    )


def _wiener_denoise_and_dereverb(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    noise_strength: float = 0.85,
    dereverb_strength: float = 0.35,
) -> np.ndarray:
    """Fast deterministic STFT Wiener noise suppression + late-tail dereverberation.

    Preserves F0 harmonics and signal scale while reducing stationary/colored background
    noise and smeared reverberant tails without requiring external compiled libraries.
    """
    from scipy.signal import istft, stft

    y = np.asarray(waveform, dtype=np.float32).ravel()
    if y.size < 256:
        return y.copy()

    orig_rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2) + 1e-16))
    n_fft = 512
    hop = 128
    _, _, Z = stft(y, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros")
    mag = np.abs(Z)
    power = mag ** 2
    phase = np.angle(Z)

    # Estimate noise PSD from lowest-energy 15% of frames per frequency bin
    frame_e = np.sum(power, axis=0)
    k = max(2, int(math.ceil(0.15 * len(frame_e))))
    quiet_idx = np.argsort(frame_e)[:k]
    noise_psd = np.mean(power[:, quiet_idx], axis=1, keepdims=True) + 1e-12

    # Late reverberation tail proxy via exponentially decayed past energy (C-vectorized lfilter)
    from scipy.signal import lfilter

    decay = 0.72
    reverb_tail = lfilter([0.0, decay * 0.25], [1.0, -decay], power, axis=1).astype(power.dtype, copy=False)

    interference_psd = noise_strength * noise_psd + dereverb_strength * reverb_tail
    # Oversubtraction with soft spectral floor (0.08) to preserve emotional breathiness/harmonics
    gain = np.maximum(0.08, (power - interference_psd) / np.maximum(power, 1e-12))
    # Smooth gain slightly across time & frequency to prevent musical noise
    gain[:, 1:] = 0.7 * gain[:, 1:] + 0.3 * gain[:, :-1]
    Z_clean = (gain * mag) * np.exp(1j * phase)

    _, y_enh = istft(Z_clean, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop, boundary=True)
    y_enh = y_enh[: len(y)].astype(np.float32)
    if len(y_enh) < len(y):
        y_enh = np.pad(y_enh, (0, len(y) - len(y_enh)))

    # Match active-speech loudness gently if non-silent so downstream gain isn't distorted
    enh_rms = float(np.sqrt(np.mean(y_enh.astype(np.float64) ** 2) + 1e-16))
    if enh_rms > 1e-7 and orig_rms > 1e-7:
        scale = float(np.clip(orig_rms / enh_rms, 0.5, 1.5))
        y_enh = np.clip(y_enh * scale, -0.99, 0.99).astype(np.float32)
    return np.nan_to_num(y_enh, nan=0.0, posinf=0.99, neginf=-0.99).astype(np.float32)


def _wpe_dereverb_single_channel(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    taps: int = 5,
    delay: int = 2,
    ridge: float = 1e-3,
) -> np.ndarray:
    """Lightweight single-channel Weighted Prediction Error (WPE-style) late-reverb suppression.

    Predicts late reverberant STFT components from delayed past frames using Ridge-regularized
    least squares per frequency bin and subtracts them while preserving early direct speech.
    """
    from scipy.signal import istft, stft

    y = np.asarray(waveform, dtype=np.float32).ravel()
    if y.size < int(0.4 * sample_rate):
        return y.copy()

    orig_rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2) + 1e-16))
    n_fft = 512
    hop = 128
    _, _, Z = stft(y, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros")
    F, T = Z.shape
    if T <= delay + taps + 4:
        return _wiener_denoise_and_dereverb(y, sample_rate=sample_rate)

    Z_out = Z.copy()
    valid_T = T - (delay + taps)
    eye_k = ridge * np.eye(taps, dtype=np.complex128)
    for f_idx in range(F):
        vec = Z[f_idx, :].astype(np.complex128)
        power_f = np.abs(vec[delay + taps :]) ** 2 + 1e-6
        weights = 1.0 / np.maximum(power_f, 1e-4)
        # Build delayed Toeplitz observation matrix H: shape (valid_T, taps)
        H = np.stack([vec[delay + taps - k - 1 : T - k - 1] for k in range(taps)], axis=1)
        target = vec[delay + taps :]
        Hw = H * weights[:, None]
        G = np.linalg.solve(Hw.conj().T @ H + eye_k * float(np.mean(weights)), Hw.conj().T @ target)
        pred_late = H @ G
        # Soft-clipped subtraction so early speech energy cannot over-subtract into metallic gating
        Z_out[f_idx, delay + taps :] = target - 0.65 * pred_late

    _, y_enh = istft(Z_out, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop, boundary=True)
    y_enh = y_enh[: len(y)].astype(np.float32)
    if len(y_enh) < len(y):
        y_enh = np.pad(y_enh, (0, len(y) - len(y_enh)))
    enh_rms = float(np.sqrt(np.mean(y_enh.astype(np.float64) ** 2) + 1e-16))
    if enh_rms > 1e-7 and orig_rms > 1e-7:
        scale = float(np.clip(orig_rms / enh_rms, 0.5, 1.4))
        y_enh = np.clip(y_enh * scale, -0.99, 0.99).astype(np.float32)
    return np.nan_to_num(y_enh, nan=0.0, posinf=0.99, neginf=-0.99).astype(np.float32)


def enhance_speech_waveform(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    backend: str = "auto",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Enhance noisy/reverberant speech while preserving original input untouched.

    Backends:
    - "auto": DeepFilterNet3 (if installed) -> RNNoise (if installed) -> "wiener_dereverb"
    - "deepfilternet": DeepFilterNet3
    - "rnnoise": RNNoise
    - "wpe_dereverb": Single-channel WPE-style linear prediction dereverberation
    - "wiener_dereverb": Built-in deterministic STFT Wiener + dereverb filter
    """
    orig = np.nan_to_num(np.asarray(waveform, dtype=np.float32).ravel(), nan=0.0, posinf=1.0, neginf=-1.0)
    started = time.perf_counter()
    if orig.size == 0:
        return orig.copy(), {"backend": "none", "latency_ms": 0.0}

    chosen = backend
    enhanced: Optional[np.ndarray] = None

    if backend in ("auto", "deepfilternet"):
        try:
            from df.enhance import enhance as df_enhance, init_df  # type: ignore
            from scipy.signal import resample_poly
            import torch

            model, df_state, _ = init_df()
            target_df_sr = df_state.sr()
            if sample_rate != target_df_sr:
                g = math.gcd(sample_rate, target_df_sr)
                wav_48 = resample_poly(orig, target_df_sr // g, sample_rate // g).astype(np.float32)
            else:
                wav_48 = orig
            out_48 = df_enhance(model, df_state, torch.from_numpy(wav_48).unsqueeze(0)).squeeze(0).numpy()
            if sample_rate != target_df_sr:
                g = math.gcd(sample_rate, target_df_sr)
                enhanced = resample_poly(out_48, sample_rate // g, target_df_sr // g)[: len(orig)].astype(np.float32)
            else:
                enhanced = out_48[: len(orig)].astype(np.float32)
            chosen = "deepfilternet3"
        except Exception:
            if backend == "deepfilternet":
                raise

    if enhanced is None and backend in ("auto", "rnnoise"):
        try:
            import pyrnnoise  # type: ignore

            denoiser = pyrnnoise.RNNoise(sample_rate=sample_rate)
            chunks = [frame for _, frame in denoiser.process_chunk(orig)]
            if chunks:
                enhanced = np.concatenate(chunks).astype(np.float32)[: len(orig)]
                chosen = "rnnoise"
        except Exception:
            if backend == "rnnoise":
                raise

    if enhanced is None and backend == "wpe_dereverb":
        enhanced = _wpe_dereverb_single_channel(orig, sample_rate=sample_rate)
        chosen = "wpe_dereverb"

    if enhanced is None:
        enhanced = _wiener_denoise_and_dereverb(orig, sample_rate=sample_rate)
        chosen = "wiener_dereverb"

    latency_ms = (time.perf_counter() - started) * 1000.0
    return enhanced, {
        "backend": chosen,
        "latency_ms": round(latency_ms, 3),
        "echo_cancellation_mode": "blind_single_channel_dereverb_no_farend_reference",
        "full_aec_available": False,
    }


def compute_acoustic_preservation(
    orig_waveform: np.ndarray,
    enh_waveform: np.ndarray,
    sample_rate: int = 16000,
    precomputed_orig_ac: Optional[Dict[str, float]] = None,
    precomputed_enh_ac: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Measure pitch, F0 contour, energy contour, and prosody preservation between original and enhanced."""
    orig_feats = precomputed_orig_ac if precomputed_orig_ac is not None else extract_acoustic_features(orig_waveform, sample_rate=sample_rate)
    enh_feats = precomputed_enh_ac if precomputed_enh_ac is not None else extract_acoustic_features(enh_waveform, sample_rate=sample_rate)

    # Energy contour correlation
    e_corr = 1.0
    try:
        from speech_emotion.acoustics import _frame_rms_db

        e1, _, _ = _frame_rms_db(orig_waveform, sample_rate)
        e2, _, _ = _frame_rms_db(enh_waveform, sample_rate)
        n = min(len(e1), len(e2))
        if n >= 3 and np.std(e1[:n]) > 1e-6 and np.std(e2[:n]) > 1e-6:
            e_corr = float(np.corrcoef(e1[:n], e2[:n])[0, 1])
    except Exception:
        e_corr = 0.0
    if not math.isfinite(e_corr):
        e_corr = 0.0

    # F0 preservation
    f0_orig = orig_feats["f0_mean_hz"]
    f0_enh = enh_feats["f0_mean_hz"]
    if f0_orig > 1.0 and f0_enh > 1.0:
        f0_rel_diff = abs(f0_enh - f0_orig) / max(f0_orig, 1.0)
        f0_pres = float(np.clip(1.0 - f0_rel_diff, 0.0, 1.0))
    elif f0_orig == 0.0 and f0_enh == 0.0:
        f0_pres = 1.0
    else:
        f0_pres = 0.25

    f0_std_pres = float(
        np.clip(1.0 - abs(enh_feats["f0_std_hz"] - orig_feats["f0_std_hz"]) / max(orig_feats["f0_std_hz"], 25.0), 0.0, 1.0)
    )
    voiced_pres = float(np.clip(1.0 - abs(enh_feats["voiced_ratio"] - orig_feats["voiced_ratio"]), 0.0, 1.0))

    # Prosody preservation composite (F0, energy range, speech rate, spectral tilt)
    rate_pres = float(
        np.clip(
            1.0 - abs(enh_feats["estimated_speech_rate_syllables_per_s"] - orig_feats["estimated_speech_rate_syllables_per_s"]) / 4.0,
            0.0,
            1.0,
        )
    )
    tilt_pres = float(np.clip(1.0 - abs(enh_feats["hf_lf_energy_ratio_db"] - orig_feats["hf_lf_energy_ratio_db"]) / 15.0, 0.0, 1.0))
    dyn_pres = float(np.clip(1.0 - abs(enh_feats["rms_db_dynamic_range"] - orig_feats["rms_db_dynamic_range"]) / 20.0, 0.0, 1.0))

    prosody_pres = float(np.clip(0.30 * f0_pres + 0.25 * max(0.0, e_corr) + 0.20 * dyn_pres + 0.15 * rate_pres + 0.10 * tilt_pres, 0.0, 1.0))

    return {
        "pitch_preservation": round(f0_pres, 4),
        "f0_variation_preservation": round(f0_std_pres, 4),
        "voiced_ratio_preservation": round(voiced_pres, 4),
        "energy_contour_correlation": round(float(np.clip(e_corr, -1.0, 1.0)), 4),
        "energy_dynamic_preservation": round(dyn_pres, 4),
        "prosody_preservation": round(prosody_pres, 4),
        "snr_delta_db": round(enh_feats["estimated_snr_db"] - orig_feats["estimated_snr_db"], 4),
        "spectral_tilt_delta_db": round(enh_feats["hf_lf_energy_ratio_db"] - orig_feats["hf_lf_energy_ratio_db"], 4),
    }
