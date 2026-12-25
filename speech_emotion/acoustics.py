"""Comprehensive acoustic, prosodic, VAD, and signal-integrity feature extraction.

Provides deterministic, finite (never NaN/Inf) utterance-level descriptors for:
- Pitch / F0 and pitch variation (YIN + voiced-frame gating)
- Energy contours, RMS energy, speech intensity, and dynamic range
- Voice tone descriptors (spectral centroid, bandwidth, rolloff, flatness, contrast, ZCR, HF/LF tilt)
- Speech rate (syllabic nucleus onset estimate) and pause statistics
- Voice activity detection (Silero VAD when available + adaptive energy-flatness fallback)
- Silence detection, audio clipping detection, duration, and signal validation
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from speech_emotion.audio_loader import AudioLoadStatus, AudioMetadata, load_audio


# Deterministic 36-dimensional acoustic feature schema
ACOUSTIC_FEATURE_NAMES: Tuple[str, ...] = (
    "f0_mean_hz",
    "f0_std_hz",
    "f0_min_hz",
    "f0_max_hz",
    "f0_range_hz",
    "f0_iqr_hz",
    "f0_slope_hz_per_s",
    "voiced_ratio",
    "unvoiced_ratio",
    "rms_db_mean",
    "rms_db_std",
    "rms_db_min",
    "rms_db_max",
    "rms_db_dynamic_range",
    "energy_slope_db_per_s",
    "energy_peak_to_mean_ratio",
    "spectral_centroid_mean",
    "spectral_centroid_std",
    "spectral_bandwidth_mean",
    "spectral_rolloff_mean",
    "spectral_flatness_mean",
    "spectral_contrast_mean",
    "zcr_mean",
    "zcr_std",
    "hf_lf_energy_ratio_db",
    "estimated_speech_rate_syllables_per_s",
    "speech_activity_ratio",
    "pause_count",
    "pause_total_s",
    "pause_mean_s",
    "pause_max_s",
    "audio_duration_s",
    "clipping_ratio",
    "clipped_sample_count",
    "estimated_snr_db",
    "low_volume_flag",
)

ACOUSTIC_FEATURE_DIM: int = len(ACOUSTIC_FEATURE_NAMES)  # 36


@dataclasses.dataclass
class VADResult:
    """Voice activity detection result for a mono waveform."""

    segments: List[Tuple[float, float]]
    speech_duration_s: float
    total_duration_s: float
    speech_ratio: float
    pause_segments: List[Tuple[float, float]]
    pause_count: int
    pause_total_s: float
    pause_mean_s: float
    pause_max_s: float
    backend: str
    frame_mask: np.ndarray


_SILERO_CACHE: Dict[str, Any] = {"checked": False, "model": None, "get_speech_timestamps": None}


def _load_silero_vad() -> Tuple[Any, Any]:
    if _SILERO_CACHE["checked"]:
        return _SILERO_CACHE["model"], _SILERO_CACHE["get_speech_timestamps"]
    _SILERO_CACHE["checked"] = True
    try:
        from silero_vad import get_speech_timestamps, load_silero_vad  # type: ignore

        model = load_silero_vad()
        _SILERO_CACHE["model"] = model
        _SILERO_CACHE["get_speech_timestamps"] = get_speech_timestamps
    except Exception:
        _SILERO_CACHE["model"] = None
        _SILERO_CACHE["get_speech_timestamps"] = None
    return _SILERO_CACHE["model"], _SILERO_CACHE["get_speech_timestamps"]


def _sanitize_waveform(waveform: np.ndarray) -> np.ndarray:
    arr = np.asarray(waveform, dtype=np.float32).ravel()
    if arr.size == 0:
        return arr
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
    return arr


def _frame_rms_db(y: np.ndarray, sr: int, frame_ms: float = 25.0, hop_ms: float = 10.0) -> Tuple[np.ndarray, int, int]:
    frame_len = max(16, int(round(sr * frame_ms / 1000.0)))
    hop_len = max(8, int(round(sr * hop_ms / 1000.0)))
    if len(y) < frame_len:
        rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2) + 1e-16))
        return np.array([20.0 * math.log10(rms)], dtype=np.float64), frame_len, hop_len
    n_frames = 1 + (len(y) - frame_len) // hop_len
    idx = np.arange(frame_len)[None, :] + (np.arange(n_frames) * hop_len)[:, None]
    frames = y[idx].astype(np.float64)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-16)
    return 20.0 * np.log10(rms), frame_len, hop_len


def _mask_to_segments(mask: np.ndarray, hop_s: float, total_s: float, min_speech_s: float = 0.08, merge_gap_s: float = 0.12) -> List[Tuple[float, float]]:
    if mask.size == 0 or not np.any(mask):
        return []
    raw: List[Tuple[float, float]] = []
    in_seg = False
    start = 0.0
    for i, flag in enumerate(mask):
        t = i * hop_s
        if flag and not in_seg:
            in_seg = True
            start = t
        elif not flag and in_seg:
            in_seg = False
            raw.append((start, min(total_s, t)))
    if in_seg:
        raw.append((start, total_s))

    # Merge short gaps
    merged: List[Tuple[float, float]] = []
    for seg_s, seg_e in raw:
        if not merged:
            merged.append((seg_s, seg_e))
        elif seg_s - merged[-1][1] <= merge_gap_s:
            merged[-1] = (merged[-1][0], max(merged[-1][1], seg_e))
        else:
            merged.append((seg_s, seg_e))

    return [(round(s, 4), round(e, 4)) for s, e in merged if (e - s) >= min_speech_s]


def detect_voice_activity(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    prefer_silero: bool = True,
) -> VADResult:
    """Detect speech and pause segments via Silero VAD or adaptive energy VAD."""
    y = _sanitize_waveform(waveform)
    total_s = float(len(y) / max(sample_rate, 1))
    if len(y) == 0 or total_s <= 0.0:
        return VADResult([], 0.0, 0.0, 0.0, [], 0, 0.0, 0.0, 0.0, "empty", np.zeros(0, dtype=bool))

    overall_rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2) + 1e-16))
    overall_db = 20.0 * math.log10(overall_rms)
    frame_db, _, hop_len = _frame_rms_db(y, sample_rate)
    hop_s = hop_len / float(sample_rate)

    if overall_db < -60.0:
        return VADResult(
            segments=[],
            speech_duration_s=0.0,
            total_duration_s=total_s,
            speech_ratio=0.0,
            pause_segments=[(0.0, round(total_s, 4))] if total_s > 0 else [],
            pause_count=1 if total_s > 0 else 0,
            pause_total_s=total_s,
            pause_mean_s=total_s,
            pause_max_s=total_s,
            backend="silence_gate",
            frame_mask=np.zeros(len(frame_db), dtype=bool),
        )

    backend = "adaptive_energy_vad"
    segments: List[Tuple[float, float]] = []
    frame_mask = np.zeros(len(frame_db), dtype=bool)

    if prefer_silero and sample_rate in (8000, 16000):
        model, get_ts = _load_silero_vad()
        if model is not None and get_ts is not None:
            try:
                import torch

                ts = get_ts(torch.from_numpy(y), model, sampling_rate=sample_rate, return_seconds=True)
                segments = [(float(seg["start"]), float(seg["end"])) for seg in ts if float(seg["end"]) > float(seg["start"])]
                for s, e in segments:
                    i0 = max(0, int(s / hop_s))
                    i1 = min(len(frame_mask), int(math.ceil(e / hop_s)))
                    frame_mask[i0:i1] = True
                backend = "silero_vad"
            except Exception:
                segments = []

    if backend != "silero_vad":
        p95 = float(np.percentile(frame_db, 95))
        p15 = float(np.percentile(frame_db, 15))
        dyn = p95 - p15
        if dyn < 4.0:
            # Stationary tone or constant noise: treat above -55 dB as active only if non-flat
            thresh_db = max(-55.0, p95 - 12.0)
        else:
            thresh_db = max(-55.0, p15 + 0.35 * dyn, p95 - 26.0)
        frame_mask = frame_db >= thresh_db
        segments = _mask_to_segments(frame_mask, hop_s=hop_s, total_s=total_s)

    speech_dur = float(sum(max(0.0, e - s) for s, e in segments))
    speech_ratio = float(min(1.0, max(0.0, speech_dur / max(total_s, 1e-8))))

    # Interior pauses (between detected speech segments) plus explicit leading/trailing if multiple segments
    pauses: List[Tuple[float, float]] = []
    for idx in range(len(segments) - 1):
        p_s = segments[idx][1]
        p_e = segments[idx + 1][0]
        if p_e - p_s >= 0.08:
            pauses.append((round(p_s, 4), round(p_e, 4)))

    pause_durs = [e - s for s, e in pauses]
    pause_total = float(sum(pause_durs))
    pause_mean = float(np.mean(pause_durs)) if pause_durs else 0.0
    pause_max = float(np.max(pause_durs)) if pause_durs else 0.0

    return VADResult(
        segments=segments,
        speech_duration_s=speech_dur,
        total_duration_s=total_s,
        speech_ratio=speech_ratio,
        pause_segments=pauses,
        pause_count=len(pauses),
        pause_total_s=pause_total,
        pause_mean_s=pause_mean,
        pause_max_s=pause_max,
        backend=backend,
        frame_mask=frame_mask,
    )


def detect_audio_clipping(waveform: np.ndarray, threshold: float = 0.985) -> Tuple[bool, float, int]:
    """Detect clipped/saturated samples near +/- 1.0 full scale."""
    y = _sanitize_waveform(waveform)
    if y.size == 0:
        return False, 0.0, 0
    clipped_count = int(np.sum(np.abs(y) >= threshold))
    ratio = float(clipped_count / max(y.size, 1))
    return ratio >= 0.002 or clipped_count >= 16, ratio, clipped_count


def estimate_snr_db(waveform: np.ndarray, sample_rate: int = 16000, vad: Optional[VADResult] = None) -> float:
    """Estimate non-intrusive active-speech SNR in dB using VAD frame energy percentiles."""
    y = _sanitize_waveform(waveform)
    if y.size == 0:
        return 0.0
    frame_db, _, _ = _frame_rms_db(y, sample_rate)
    if frame_db.size < 4:
        return 20.0
    vad_res = vad or detect_voice_activity(y, sample_rate, prefer_silero=False)
    mask = vad_res.frame_mask
    if mask.size == frame_db.size and np.any(mask) and np.any(~mask):
        sig_db = float(np.percentile(frame_db[mask], 75))
        noise_db = float(np.percentile(frame_db[~mask], 25))
    else:
        sig_db = float(np.percentile(frame_db, 90))
        noise_db = float(np.percentile(frame_db, 10))
    snr = float(np.clip(sig_db - noise_db, -10.0, 60.0))
    return snr if math.isfinite(snr) else 0.0


def _estimate_syllable_rate(y: np.ndarray, sr: int, vad: VADResult) -> float:
    """Estimate speech rate (syllable-like energy envelope peaks per second of speech)."""
    if vad.speech_duration_s < 0.25 or y.size < int(0.25 * sr):
        return 0.0
    frame_db, _, hop_len = _frame_rms_db(y, sr, frame_ms=30.0, hop_ms=10.0)
    if frame_db.size < 5:
        return 0.0
    # Smooth energy envelope (~50 ms)
    kernel = np.ones(5, dtype=np.float64) / 5.0
    env = np.convolve(frame_db, kernel, mode="same")
    active = vad.frame_mask if vad.frame_mask.size == env.size else np.ones(env.size, dtype=bool)
    p50 = float(np.percentile(env[active], 50)) if np.any(active) else float(np.median(env))
    # Local maxima separated by >= 90 ms (~9 frames at 10 ms hop)
    peaks = 0
    last_peak = -10
    for i in range(1, len(env) - 1):
        if not active[i]:
            continue
        if env[i] > env[i - 1] and env[i] >= env[i + 1] and env[i] >= p50 + 1.5:
            if i - last_peak >= 9:
                peaks += 1
                last_peak = i
    rate = float(peaks / max(vad.speech_duration_s, 0.25))
    return float(np.clip(rate, 0.0, 12.0))


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def extract_acoustic_features(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    prefer_silero_vad: bool = False,
    vad: Optional[VADResult] = None,
) -> Dict[str, float]:
    """Extract deterministic, finite 36-feature acoustic & prosody dictionary."""
    y = _sanitize_waveform(waveform)
    if y.size == 0 or sample_rate <= 0:
        return {name: 0.0 for name in ACOUSTIC_FEATURE_NAMES}

    duration_s = float(len(y) / sample_rate)
    vad = vad or detect_voice_activity(y, sample_rate=sample_rate, prefer_silero=prefer_silero_vad)
    _, clipping_ratio, clipped_count = detect_audio_clipping(y)
    snr_db = estimate_snr_db(y, sample_rate=sample_rate, vad=vad)

    frame_db, _, hop_len = _frame_rms_db(y, sample_rate, frame_ms=25.0, hop_ms=10.0)
    rms_mean_db = _safe_float(20.0 * math.log10(float(np.sqrt(np.mean(y.astype(np.float64) ** 2) + 1e-16))))
    rms_std_db = _safe_float(np.std(frame_db))
    rms_min_db = _safe_float(np.min(frame_db))
    rms_max_db = _safe_float(np.max(frame_db))
    dyn_range = max(0.0, rms_max_db - rms_min_db)

    if len(frame_db) >= 2:
        t_frames = np.arange(len(frame_db), dtype=np.float64) * (hop_len / float(sample_rate))
        energy_slope = _safe_float(np.polyfit(t_frames, frame_db, 1)[0])
    else:
        energy_slope = 0.0

    lin_rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2) + 1e-16))
    peak_amp = float(np.max(np.abs(y)))
    peak_to_mean = _safe_float(peak_amp / max(lin_rms, 1e-8))

    # Spectral & Pitch via librosa (with safe fallbacks for very short signals)
    f0_vals = np.zeros(0, dtype=np.float64)
    voiced_ratio = 0.0
    cent_mean = cent_std = bw_mean = rolloff_mean = flat_mean = contrast_mean = zcr_mean = zcr_std = 0.0
    hf_lf_ratio_db = 0.0

    try:
        import librosa

        n_fft = min(1024, max(256, 2 ** int(math.floor(math.log2(max(256, len(y)))))))
        hop = min(256, max(64, n_fft // 4))
        S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop)) + 1e-10
        S_pow = S ** 2
        freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=n_fft)

        cent = librosa.feature.spectral_centroid(S=S, sr=sample_rate)[0]
        bw = librosa.feature.spectral_bandwidth(S=S, sr=sample_rate)[0]
        roll = librosa.feature.spectral_rolloff(S=S, sr=sample_rate)[0]
        flat = librosa.feature.spectral_flatness(S=S)[0]
        zcr = librosa.feature.zero_crossing_rate(y, frame_length=n_fft, hop_length=hop)[0]

        cent_mean = _safe_float(np.mean(cent))
        cent_std = _safe_float(np.std(cent))
        bw_mean = _safe_float(np.mean(bw))
        rolloff_mean = _safe_float(np.mean(roll))
        flat_mean = _safe_float(np.mean(flat))
        zcr_mean = _safe_float(np.mean(zcr))
        zcr_std = _safe_float(np.std(zcr))

        try:
            contrast = librosa.feature.spectral_contrast(S=S, sr=sample_rate, n_bands=min(6, max(2, int(math.log2(n_fft)) - 3)))
            contrast_mean = _safe_float(np.mean(contrast))
        except Exception:
            contrast_mean = 0.0

        # Spectral tilt / HF-to-LF energy ratio (>1000 Hz vs <=1000 Hz)
        lf_mask = freqs <= 1000.0
        hf_mask = freqs > 1000.0
        lf_e = float(np.mean(S_pow[lf_mask])) if np.any(lf_mask) else 1e-12
        hf_e = float(np.mean(S_pow[hf_mask])) if np.any(hf_mask) else 1e-12
        hf_lf_ratio_db = _safe_float(10.0 * math.log10(max(hf_e, 1e-12) / max(lf_e, 1e-12)))

        # Pitch / F0 using YIN when signal is long enough & non-silent
        if len(y) >= 512 and rms_mean_db > -58.0:
            yin_len = min(2048, len(y))
            f0 = librosa.yin(y, fmin=65.0, fmax=450.0, sr=sample_rate, frame_length=yin_len, hop_length=hop)
            f0_frame_db, _, _ = _frame_rms_db(y, sample_rate, frame_ms=yin_len * 1000.0 / sample_rate, hop_ms=hop * 1000.0 / sample_rate)
            n_f = min(len(f0), len(f0_frame_db))
            f0 = f0[:n_f]
            energy_ok = f0_frame_db[:n_f] >= (np.percentile(f0_frame_db[:n_f], 95) - 28.0)
            valid_f0 = np.isfinite(f0) & (f0 > 68.0) & (f0 < 440.0) & energy_ok
            # Also exclude pure noise where flatness is high (>0.45)
            if len(flat) >= n_f:
                valid_f0 = valid_f0 & (flat[:n_f] < 0.45)
            voiced_ratio = float(np.mean(valid_f0)) if n_f > 0 else 0.0
            f0_vals = f0[valid_f0]
    except Exception:
        pass

    if f0_vals.size > 0:
        f0_mean = _safe_float(np.mean(f0_vals))
        f0_std = _safe_float(np.std(f0_vals))
        f0_min = _safe_float(np.min(f0_vals))
        f0_max = _safe_float(np.max(f0_vals))
        f0_range = max(0.0, f0_max - f0_min)
        f0_iqr = _safe_float(np.percentile(f0_vals, 75) - np.percentile(f0_vals, 25))
        if f0_vals.size >= 2:
            t_f0 = np.arange(f0_vals.size, dtype=np.float64) * 0.016
            f0_slope = _safe_float(np.polyfit(t_f0, f0_vals, 1)[0])
        else:
            f0_slope = 0.0
    else:
        f0_mean = f0_std = f0_min = f0_max = f0_range = f0_iqr = f0_slope = 0.0

    speech_rate = _estimate_syllable_rate(y, sample_rate, vad)

    out: Dict[str, float] = {
        "f0_mean_hz": f0_mean,
        "f0_std_hz": f0_std,
        "f0_min_hz": f0_min,
        "f0_max_hz": f0_max,
        "f0_range_hz": f0_range,
        "f0_iqr_hz": f0_iqr,
        "f0_slope_hz_per_s": f0_slope,
        "voiced_ratio": _safe_float(voiced_ratio),
        "unvoiced_ratio": _safe_float(1.0 - voiced_ratio),
        "rms_db_mean": rms_mean_db,
        "rms_db_std": rms_std_db,
        "rms_db_min": rms_min_db,
        "rms_db_max": rms_max_db,
        "rms_db_dynamic_range": _safe_float(dyn_range),
        "energy_slope_db_per_s": energy_slope,
        "energy_peak_to_mean_ratio": peak_to_mean,
        "spectral_centroid_mean": cent_mean,
        "spectral_centroid_std": cent_std,
        "spectral_bandwidth_mean": bw_mean,
        "spectral_rolloff_mean": rolloff_mean,
        "spectral_flatness_mean": flat_mean,
        "spectral_contrast_mean": contrast_mean,
        "zcr_mean": zcr_mean,
        "zcr_std": zcr_std,
        "hf_lf_energy_ratio_db": hf_lf_ratio_db,
        "estimated_speech_rate_syllables_per_s": speech_rate,
        "speech_activity_ratio": _safe_float(vad.speech_ratio),
        "pause_count": float(vad.pause_count),
        "pause_total_s": _safe_float(vad.pause_total_s),
        "pause_mean_s": _safe_float(vad.pause_mean_s),
        "pause_max_s": _safe_float(vad.pause_max_s),
        "audio_duration_s": _safe_float(duration_s),
        "clipping_ratio": _safe_float(clipping_ratio),
        "clipped_sample_count": float(clipped_count),
        "estimated_snr_db": _safe_float(snr_db),
        "low_volume_flag": 1.0 if rms_mean_db < -40.0 else 0.0,
    }
    for key, val in out.items():
        if not math.isfinite(val):
            out[key] = 0.0
    return out


def extract_acoustic_vector(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    prefer_silero_vad: bool = False,
    vad: Optional[VADResult] = None,
) -> np.ndarray:
    """Return fixed-shape (36,) finite float32 vector matching ACOUSTIC_FEATURE_NAMES."""
    feats = extract_acoustic_features(waveform, sample_rate=sample_rate, prefer_silero_vad=prefer_silero_vad, vad=vad)
    vec = np.array([feats[name] for name in ACOUSTIC_FEATURE_NAMES], dtype=np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def extract_acoustics_from_file(
    file_path: Union[str, Path],
    target_sr: int = 16000,
    min_duration: float = 0.05,
    max_duration: float = 60.0,
    silence_threshold_db: float = -60.0,
) -> Tuple[Optional[Dict[str, float]], AudioMetadata]:
    """Safely load WAV file and extract acoustic features, catching corrupt/silent files."""
    waveform, meta = load_audio(
        file_path,
        target_sr=target_sr,
        mono=True,
        min_duration=min_duration,
        max_duration=max_duration,
        silence_threshold_db=silence_threshold_db,
    )
    if not meta.is_valid:
        return None, meta
    return extract_acoustic_features(waveform, sample_rate=meta.sample_rate), meta
