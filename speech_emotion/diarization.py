"""Lightweight multi-speaker detection, speaker diarization, DER metric, and per-speaker SER.

Uses `pyannote.audio` when installed and configured with an authorized HF token,
and otherwise provides a deterministic VAD + enriched spectral/prosodic speaker
clustering diarizer with:
- Speaker segment & change-point timestamps
- Short-segment merging & single-speaker fallback
- Heuristic overlapping-speech warning detection
- Locked WavLM per-speaker emotion inference
- Exact permutation-invariant Diarization Error Rate (DER) evaluation
"""

from __future__ import annotations

import os
from itertools import permutations
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering

from speech_emotion.acoustics import detect_voice_activity, extract_acoustic_features
from speech_emotion.config import AudioConfig
from speech_emotion.feature_extraction import MFCCExtractor


def _extract_speaker_embedding(
    segment: np.ndarray,
    sample_rate: int,
    extractor: MFCCExtractor,
) -> np.ndarray:
    """Extract fast normalized speaker-discriminative MFCC + spectral envelope vector (~0.5ms)."""
    mfcc_vec = extractor.extract(segment, sr=sample_rate).astype(np.float64)
    if len(mfcc_vec) >= 40:
        mfcc_timbre = np.concatenate([mfcc_vec[1:20], mfcc_vec[21:]]) / 25.0
    elif len(mfcc_vec) > 1:
        mfcc_timbre = mfcc_vec[1:] / 25.0
    else:
        mfcc_timbre = mfcc_vec / 25.0

    # Fast FFT spectral centroid, bandwidth & low/mid/high subband energy ratio (avoids slow pyin)
    arr = np.asarray(segment, dtype=np.float64).ravel()
    n_fft = min(2048, max(256, len(arr)))
    win = np.hanning(n_fft)
    mag = np.abs(np.fft.rfft(arr[:n_fft] * win)) + 1e-12
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / max(sample_rate, 1))
    power = mag ** 2
    total_p = float(np.sum(power)) + 1e-12
    centroid = float(np.sum(freqs * power) / total_p)
    spread = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * power) / total_p))
    low_r = float(np.sum(power[freqs < 300.0]) / total_p)
    mid_r = float(np.sum(power[(freqs >= 300.0) & (freqs < 2000.0)]) / total_p)
    hi_r = float(np.sum(power[freqs >= 2000.0]) / total_p)
    extra = np.array([centroid / 1500.0, spread / 1500.0, low_r, mid_r, hi_r], dtype=np.float64)

    vec = np.nan_to_num(np.concatenate([mfcc_timbre, extra]), nan=0.0, posinf=0.0, neginf=0.0)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-8)


def _detect_overlapping_speech_windows(
    waveform: np.ndarray,
    segments: Sequence[Dict[str, Any]],
    sample_rate: int = 16000,
) -> List[Dict[str, Any]]:
    """Heuristic single-channel check for possible overlapping speech (high multi-band flux + flatness)."""
    arr = np.asarray(waveform, dtype=np.float32).ravel()
    overlaps: List[Dict[str, Any]] = []
    if arr.size < int(0.4 * sample_rate):
        return overlaps
    for seg in segments:
        i0 = max(0, int(seg["start"] * sample_rate))
        i1 = min(len(arr), int(seg["end"] * sample_rate))
        chunk = arr[i0:i1]
        if len(chunk) < int(0.5 * sample_rate):
            continue
        # Compare zero-crossing variability + spectral flatness; overlapping voices raise bandwidth & variance
        frame_len = int(0.03 * sample_rate)
        hop = int(0.015 * sample_rate)
        n_frames = 1 + (len(chunk) - frame_len) // hop
        if n_frames < 5:
            continue
        idx = np.arange(frame_len)[None, :] + (np.arange(n_frames) * hop)[:, None]
        frames = chunk[idx].astype(np.float64)
        rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
        zcr = np.mean(np.abs(np.diff(np.signbit(frames), axis=1)), axis=1)
        spec = np.abs(np.fft.rfft(frames * np.hanning(frame_len), axis=1)) + 1e-12
        geom = np.exp(np.mean(np.log(spec), axis=1))
        arith = np.mean(spec, axis=1)
        flatness = geom / arith
        # High active RMS with simultaneous high spectral flatness and moderate ZCR transitions
        if float(np.percentile(flatness, 80)) > 0.18 and float(np.std(zcr)) > 0.035 and float(np.mean(rms)) > 0.01:
            overlaps.append({
                "start": seg["start"],
                "end": seg["end"],
                "reason": "elevated_spectral_flatness_and_zcr_variance",
            })
    return overlaps


def _extract_wavlm_speaker_frames(waveform: np.ndarray, sample_rate: int, predictor: Any) -> Optional[np.ndarray]:
    """Run WavLM Base+ early layers [1..4] ONCE across bounded 16s chunks -> ~50 Hz speaker frame vectors."""
    backbone = getattr(predictor, "backbone", None)
    extractor = getattr(predictor, "extractor", None)
    device = getattr(predictor, "device", None)
    if backbone is None or extractor is None or device is None:
        return None
    import torch

    arr = np.asarray(waveform, dtype=np.float32).ravel()
    if arr.size < 4800:
        arr = np.pad(arr, (0, 4800 - arr.size))
    max_chunk = max(16000, int(16.0 * sample_rate))
    frame_chunks: List[np.ndarray] = []
    do_norm = getattr(extractor, "do_normalize", True)
    with torch.inference_mode():
        for pos in range(0, len(arr), max_chunk):
            seg = arr[pos : min(len(arr), pos + max_chunk)]
            if seg.size < 4800:
                seg = np.pad(seg, (0, 4800 - seg.size))
            x = torch.from_numpy(seg).to(device=device, dtype=torch.float32)
            if do_norm:
                x = (x - x.mean()) / torch.sqrt(x.var(unbiased=False) + 1e-7)
            out = backbone(x.unsqueeze(0), output_hidden_states=True)
            hs = torch.stack([h[0].float() for h in out.hidden_states[1:5]], dim=0).mean(dim=0)
            frame_chunks.append(hs.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(frame_chunks, axis=0) if frame_chunks else None


def _extract_wavlm_speaker_embedding(segment: np.ndarray, sample_rate: int, predictor: Any) -> Optional[np.ndarray]:
    """Reuse existing WavLM Base+ early layers [1..4] (pretrained on speaker mixing) without extra RAM."""
    frames = _extract_wavlm_speaker_frames(segment, sample_rate, predictor)
    if frames is None or frames.size == 0:
        return None
    vec = frames.mean(axis=0).astype(np.float64)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-8)


def _spectral_diarize_segments(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    window_s: float = 3.2,
    hop_s: float = 2.4,
    distance_threshold: float = 0.30,
    min_segment_s: float = 0.30,
    prefer_silero: bool = True,
    predictor: Any = None,
) -> Dict[str, Any]:
    """Segment active speech into speaker turns via Silero/energy VAD + cosine speaker clustering."""
    arr = np.asarray(waveform, dtype=np.float32).ravel()
    if arr.size == 0 or 20.0 * np.log10(float(np.sqrt(np.mean(arr.astype(np.float64) ** 2) + 1e-16))) < -60.0:
        return {
            "backend": "vad_spectral_clustering",
            "num_speakers": 0,
            "multi_speaker_detected": False,
            "single_speaker_fallback_used": False,
            "overlapping_speech_warning": False,
            "overlapping_segments": [],
            "speaker_changes": [],
            "short_segments_merged": 0,
            "segments": [],
        }

    vad = detect_voice_activity(arr, sample_rate=sample_rate, prefer_silero=prefer_silero)
    if not vad.segments and prefer_silero:
        # Synthetic tonal signals / non-speech fixtures fall back cleanly to adaptive energy VAD
        vad = detect_voice_activity(arr, sample_rate=sample_rate, prefer_silero=False)
    if not vad.segments:
        return {
            "backend": "vad_spectral_clustering",
            "num_speakers": 0,
            "multi_speaker_detected": False,
            "single_speaker_fallback_used": False,
            "overlapping_speech_warning": False,
            "overlapping_segments": [],
            "speaker_changes": [],
            "short_segments_merged": 0,
            "segments": [],
        }

    extractor = MFCCExtractor(AudioConfig(sample_rate=sample_rate, engine="numpy"))
    wavlm_frames = _extract_wavlm_speaker_frames(arr, sample_rate, predictor) if predictor is not None else None
    total_dur_s = max(len(arr) / float(sample_rate), 1e-6)
    sub_windows: List[Dict[str, Any]] = []
    feats: List[np.ndarray] = []

    win_samp = int(window_s * sample_rate)
    hop_samp = int(hop_s * sample_rate)
    min_samp = int(min_segment_s * sample_rate)

    def _win_emb_span(s_idx: int, e_idx: int) -> np.ndarray:
        if wavlm_frames is not None and len(wavlm_frames) > 0:
            n_f = len(wavlm_frames)
            f0 = max(0, min(n_f - 1, int(round((s_idx / float(sample_rate)) / total_dur_s * n_f))))
            f1 = max(f0 + 1, min(n_f, int(round((e_idx / float(sample_rate)) / total_dur_s * n_f))))
            vec = wavlm_frames[f0:f1].mean(axis=0).astype(np.float64)
            return vec / max(float(np.linalg.norm(vec)), 1e-8)
        return _extract_speaker_embedding(arr[s_idx:e_idx], sample_rate, extractor)

    for seg_s, seg_e in vad.segments:
        i0 = int(seg_s * sample_rate)
        i1 = int(seg_e * sample_rate)
        if i1 - i0 < min_samp:
            # Retain short segments only if total speech is short; otherwise absorb/skip below
            continue

        if i1 - i0 <= win_samp:
            feats.append(_win_emb_span(i0, i1))
            sub_windows.append({"start": round(float(seg_s), 3), "end": round(float(seg_e), 3)})
        else:
            pos = i0
            while pos < i1:
                end = min(i1, pos + win_samp)
                if end - pos >= min_samp:
                    feats.append(_win_emb_span(pos, end))
                    sub_windows.append({
                        "start": round(pos / float(sample_rate), 3),
                        "end": round(end / float(sample_rate), 3),
                    })
                if end == i1:
                    break
                pos += hop_samp

    if len(feats) == 0:
        # Short-utterance fallback: treat entire active VAD span as single speaker if non-empty
        s0, e0 = float(vad.segments[0][0]), float(vad.segments[-1][1])
        segs = [{"start": round(s0, 3), "end": round(e0, 3), "speaker": "SPEAKER_00"}]
        return {
            "backend": "vad_spectral_clustering",
            "num_speakers": 1,
            "multi_speaker_detected": False,
            "single_speaker_fallback_used": True,
            "overlapping_speech_warning": False,
            "overlapping_segments": [],
            "speaker_changes": [],
            "short_segments_merged": len(vad.segments),
            "segments": segs,
        }

    if len(feats) == 1:
        segs = [{**sub_windows[0], "speaker": "SPEAKER_00"}]
        overlaps = _detect_overlapping_speech_windows(arr, segs, sample_rate=sample_rate)
        return {
            "backend": "vad_spectral_clustering",
            "num_speakers": 1,
            "multi_speaker_detected": False,
            "single_speaker_fallback_used": True,
            "overlapping_speech_warning": bool(overlaps),
            "overlapping_segments": overlaps,
            "speaker_changes": [],
            "short_segments_merged": 0,
            "segments": segs,
        }

    X_norm = np.vstack(feats).astype(np.float64)
    # Row-normalize cleanly without subtracting global mean (preserves single-speaker cosine geometry)
    X_norm = X_norm / np.maximum(np.linalg.norm(X_norm, axis=1, keepdims=True), 1e-8)
    clustering = AgglomerativeClustering(
        n_clusters=None, metric="cosine", distance_threshold=distance_threshold, linkage="average"
    )
    labels = clustering.fit_predict(X_norm)

    # Consolidate close clusters whose centroids fall inside adaptive cosine merge threshold
    unique_lbls = sorted(set(labels.tolist()))
    if len(unique_lbls) > 1:
        centroids = {
            c: (lambda v: v / max(float(np.linalg.norm(v)), 1e-8))(np.mean(X_norm[labels == c], axis=0))
            for c in unique_lbls
        }
        sizes = {c: int(np.sum(labels == c)) for c in unique_lbls}
        ordered_c = sorted(unique_lbls, key=lambda c: sizes[c], reverse=True)
        merge_map = {c: c for c in unique_lbls}
        for c in reversed(ordered_c):
            if c == ordered_c[0]:
                continue
            best_target, best_dist = None, 2.0
            for tgt in ordered_c:
                if tgt == c or merge_map[tgt] != tgt:
                    continue
                dist = 1.0 - float(np.dot(centroids[c], centroids[tgt]))
                if dist < best_dist:
                    best_dist = dist
                    best_target = tgt
            if best_target is not None and best_dist < distance_threshold * 0.85:
                merge_map[c] = best_target
        labels = np.array([merge_map[int(lbl)] for lbl in labels], dtype=int)

    # Remap labels chronologically by first appearance (SPEAKER_00, SPEAKER_01, ...)
    remap: Dict[int, str] = {}
    raw_turns: List[Dict[str, Any]] = []
    for win, lbl in zip(sub_windows, labels):
        ilbl = int(lbl)
        if ilbl not in remap:
            remap[ilbl] = f"SPEAKER_{len(remap):02d}"
        raw_turns.append({**win, "speaker": remap[ilbl]})

    # Merge contiguous windows from the same speaker
    merged: List[Dict[str, Any]] = []
    for turn in raw_turns:
        if merged and merged[-1]["speaker"] == turn["speaker"] and turn["start"] <= merged[-1]["end"] + 0.35:
            merged[-1]["end"] = max(merged[-1]["end"], turn["end"])
        else:
            merged.append(dict(turn))

    # Suppress/merge micro-turns (<0.45s) flanked by the same speaker (short-segment smoothing)
    short_merged = 0
    if len(merged) >= 3:
        smoothed: List[Dict[str, Any]] = [merged[0]]
        for idx in range(1, len(merged) - 1):
            cur = merged[idx]
            nxt = merged[idx + 1]
            if (cur["end"] - cur["start"]) < 0.45 and smoothed[-1]["speaker"] == nxt["speaker"]:
                smoothed[-1]["end"] = max(smoothed[-1]["end"], cur["end"])
                short_merged += 1
            else:
                smoothed.append(cur)
        smoothed.append(merged[-1])
        # Re-merge adjacent identical speakers after micro-turn collapse
        merged = []
        for turn in smoothed:
            if merged and merged[-1]["speaker"] == turn["speaker"] and turn["start"] <= merged[-1]["end"] + 0.50:
                merged[-1]["end"] = max(merged[-1]["end"], turn["end"])
            else:
                merged.append(turn)

    speaker_changes: List[Dict[str, Any]] = []
    for prev_t, cur_t in zip(merged, merged[1:]):
        if prev_t["speaker"] != cur_t["speaker"]:
            speaker_changes.append({
                "timestamp_s": round(float(cur_t["start"]), 3),
                "from_speaker": prev_t["speaker"],
                "to_speaker": cur_t["speaker"],
            })

    unique_spk = sorted({t["speaker"] for t in merged})
    overlaps = _detect_overlapping_speech_windows(arr, merged, sample_rate=sample_rate)
    return {
        "backend": "vad_spectral_clustering",
        "num_speakers": len(unique_spk),
        "multi_speaker_detected": len(unique_spk) > 1,
        "single_speaker_fallback_used": len(unique_spk) == 1,
        "overlapping_speech_warning": bool(overlaps),
        "overlapping_segments": overlaps,
        "speaker_changes": speaker_changes,
        "short_segments_merged": short_merged,
        "segments": merged,
    }


def diarize_waveform(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    prefer_pyannote: bool = True,
    distance_threshold: float = 0.30,
    predictor: Any = None,
    window_s: float = 3.2,
    hop_s: float = 2.4,
) -> Dict[str, Any]:
    """Run speaker diarization using pyannote.audio (if token/weights ready) or spectral clustering."""
    if prefer_pyannote:
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
        if hf_token:
            try:
                import torch
                from pyannote.audio import Pipeline  # type: ignore

                pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=hf_token)
                diar = pipe({"waveform": torch.from_numpy(waveform).unsqueeze(0), "sample_rate": sample_rate})
                segs = [
                    {"start": round(float(turn.start), 3), "end": round(float(turn.end), 3), "speaker": str(spk)}
                    for turn, _, spk in diar.itertracks(yield_label=True)
                ]
                speakers = sorted({s["speaker"] for s in segs})
                changes = [
                    {"timestamp_s": cur["start"], "from_speaker": prv["speaker"], "to_speaker": cur["speaker"]}
                    for prv, cur in zip(segs, segs[1:]) if prv["speaker"] != cur["speaker"]
                ]
                return {
                    "backend": "pyannote/speaker-diarization-3.1",
                    "num_speakers": len(speakers),
                    "multi_speaker_detected": len(speakers) > 1,
                    "single_speaker_fallback_used": len(speakers) <= 1,
                    "overlapping_speech_warning": False,
                    "overlapping_segments": [],
                    "speaker_changes": changes,
                    "short_segments_merged": 0,
                    "segments": segs,
                }
            except Exception:
                pass
    return _spectral_diarize_segments(
        waveform,
        sample_rate=sample_rate,
        window_s=window_s,
        hop_s=hop_s,
        distance_threshold=distance_threshold,
        predictor=predictor,
    )


def compute_diarization_error_rate(
    ref_segments: Sequence[Dict[str, Any]],
    hyp_segments: Sequence[Dict[str, Any]],
    step_s: float = 0.05,
    collar_s: float = 0.0,
) -> Dict[str, Any]:
    """Compute exact permutation-mapped Diarization Error Rate (DER = Missed + FA + Confusion)."""
    max_t = max(
        [float(s["end"]) for s in ref_segments] + [float(s["end"]) for s in hyp_segments] + [0.0]
    )
    if max_t <= 0.0 or not ref_segments:
        return {"der": 0.0 if not ref_segments and not hyp_segments else 1.0, "missed_rate": 0.0, "false_alarm_rate": 0.0, "confusion_rate": 0.0, "ref_speech_s": 0.0}

    n_frames = int(np.ceil(max_t / step_s))
    ref_sets: List[set[str]] = [set() for _ in range(n_frames)]
    hyp_sets: List[set[str]] = [set() for _ in range(n_frames)]
    ignore_frames = np.zeros(n_frames, dtype=bool)

    for seg in ref_segments:
        s_t, e_t = float(seg["start"]), float(seg["end"])
        spk = str(seg["speaker"])
        for t_idx in range(max(0, int(s_t / step_s)), min(n_frames, int(np.ceil(e_t / step_s)))):
            ref_sets[t_idx].add(spk)
        if collar_s > 0.0:
            for boundary in (s_t, e_t):
                c0 = max(0, int((boundary - collar_s) / step_s))
                c1 = min(n_frames, int(np.ceil((boundary + collar_s) / step_s)))
                ignore_frames[c0:c1] = True

    for seg in hyp_segments:
        s_t, e_t = float(seg["start"]), float(seg["end"])
        spk = str(seg["speaker"])
        for t_idx in range(max(0, int(s_t / step_s)), min(n_frames, int(np.ceil(e_t / step_s)))):
            hyp_sets[t_idx].add(spk)

    ref_spks = sorted({s for st in ref_sets for s in st})
    hyp_spks = sorted({s for st in hyp_sets for s in st})
    r_idx = {s: i for i, s in enumerate(ref_spks)}
    h_idx = {s: i for i, s in enumerate(hyp_spks)}
    overlap_mat = np.zeros((len(ref_spks), len(hyp_spks)), dtype=np.float64)

    for i in range(n_frames):
        if ignore_frames[i]:
            continue
        for rs in ref_sets[i]:
            for hs in hyp_sets[i]:
                overlap_mat[r_idx[rs], h_idx[hs]] += 1.0

    mapping: Dict[str, str] = {}
    if ref_spks and hyp_spks:
        row_ind, col_ind = linear_sum_assignment(-overlap_mat)
        for ri, ci in zip(row_ind, col_ind):
            if overlap_mat[ri, ci] > 0:
                mapping[hyp_spks[ci]] = ref_spks[ri]

    total_ref = 0.0
    missed = 0.0
    false_alarm = 0.0
    confusion = 0.0
    for i in range(n_frames):
        if ignore_frames[i]:
            continue
        r_set = ref_sets[i]
        h_mapped = {mapping.get(hs, f"UNMAPPED_{hs}") for hs in hyp_sets[i]}
        nr = len(r_set)
        nh = len(h_mapped)
        n_correct = len(r_set & h_mapped)
        total_ref += nr
        missed += max(0, nr - nh)
        false_alarm += max(0, nh - nr)
        confusion += min(nr, nh) - n_correct

    if total_ref <= 0.0:
        return {"der": 0.0, "missed_rate": 0.0, "false_alarm_rate": 0.0, "confusion_rate": 0.0, "ref_speech_s": 0.0}

    return {
        "der": round(float((missed + false_alarm + confusion) / total_ref), 4),
        "missed_rate": round(float(missed / total_ref), 4),
        "false_alarm_rate": round(float(false_alarm / total_ref), 4),
        "confusion_rate": round(float(confusion / total_ref), 4),
        "ref_speech_s": round(float(total_ref * step_s), 3),
        "speaker_mapping": mapping,
    }


def predict_per_speaker_emotions(
    waveform: np.ndarray,
    predictor: Any,
    sample_rate: int = 16000,
) -> Dict[str, Any]:
    """Diarize audio (reusing predictor's WavLM early layers if available) and run SER per speaker."""
    diar = diarize_waveform(waveform, sample_rate=sample_rate, predictor=predictor)
    arr = np.asarray(waveform, dtype=np.float32).ravel()
    speaker_chunks: Dict[str, List[np.ndarray]] = {}
    for seg in diar["segments"]:
        i0 = max(0, int(seg["start"] * sample_rate))
        i1 = min(len(arr), int(seg["end"] * sample_rate))
        if i1 - i0 >= int(0.3 * sample_rate):
            speaker_chunks.setdefault(seg["speaker"], []).append(arr[i0:i1])

    per_speaker: Dict[str, Any] = {}
    for spk, chunks in speaker_chunks.items():
        combined = np.concatenate(chunks)
        res = predictor.predict_waveform(combined, sample_rate=sample_rate)
        per_speaker[spk] = {
            "duration_s": round(len(combined) / float(sample_rate), 3),
            "predicted_emotion": res["predicted_label"],
            "confidence": round(float(res["confidence"]), 6),
            "probabilities": res["probabilities"],
        }

    return {**diar, "per_speaker_emotions": per_speaker}
