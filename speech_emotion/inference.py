"""Standalone, fusion-ready Speech Emotion Recognition inference interface (v1.0).

Designed for immediate integration by the multimodal fusion and backend teams without
requiring any changes to shared `api/` or `fusion/` code.

Features:
- Canonical 7-class MELD emotion ordering:
  ('anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise')
- Supports SSL checkpoints (WavLM Base+ / HuBERT / Wav2Vec2 via SSLSpeechPredictor)
  and graceful classical MFCC fallback if specified.
- Computes 36-dim finite acoustic features, audio quality score, coaching guidance,
  optional L-RBE enhancement gating, reliability score, and ACER/CACF action tokens:
  RETAIN, REPAIR, DROP, ACQUIRE, ABSTAIN.
- Never fabricates missing optional values: uninitialized modules return explicit None.
"""

from __future__ import annotations

import inspect
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from speech_emotion.assets import ASSET_ROOT
import numpy as np

from speech_emotion.acoustics import (
    ACOUSTIC_FEATURE_NAMES,
    detect_voice_activity,
    extract_acoustic_features,
)
from speech_emotion.audio_loader import load_audio
from speech_emotion.enhancement import assess_audio_quality, enhance_speech_waveform
from speech_emotion.lrbe import LRBERepairEstimator, extract_lrbe_pair_features
from speech_emotion.model.label_mapping import MELD_CLASS_NAMES
from speech_emotion.ssl_ser import SSLSpeechPredictor

CONTRACT_VERSION = "speech_acer_contract_v1.0"
FALLBACK_SSL_CHECKPOINT = (
    ASSET_ROOT / "models" / "speech_emotion" / "selected_ssl_best" / "best_head.pt"
)
FALLBACK_LRBE_PATH = (
    ASSET_ROOT / "models" / "speech_emotion" / "lrbe" / "lrbe_estimator.joblib"
)
V2_SSL_CHECKPOINT = (
    ASSET_ROOT / "models" / "speech_emotion" / "optimized_ssl_best" / "best_optimized.pt"
)
OPTIMIZED_SSL_CHECKPOINT = V2_SSL_CHECKPOINT
V3_SSL_CHECKPOINT = (
    ASSET_ROOT / "models" / "speech_emotion" / "v3_hybrid_best" / "hybrid_v3.pt"
)
V3_2_SSL_CHECKPOINT = (
    ASSET_ROOT / "models" / "speech_emotion" / "v3_2_hybrid_best" / "hybrid_v3_2.pt"
)
V3_LRBE_PATH = (
    ASSET_ROOT / "models" / "speech_emotion" / "lrbe_v3" / "lrbe_estimator.joblib"
)
OPTIMIZED_LRBE_PATH = (
    ASSET_ROOT / "models" / "speech_emotion" / "lrbe_optimized" / "lrbe_estimator.joblib"
)
DEFAULT_SSL_CHECKPOINT = V3_2_SSL_CHECKPOINT
DEFAULT_LRBE_PATH = V3_LRBE_PATH
SUPPORTED_PRODUCTION_LANGUAGES = ("en",)
_ENGLISH_LANGUAGE_ALIASES = frozenset({"", "en", "eng", "english", "auto"})


class SpeechEmotionEngine:
    """Standalone, lazy-configurable speech inference engine for fusion handover."""

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        lrbe_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
        use_calibration: bool = True,
        enable_lrbe: bool = True,
        enable_asr: bool = False,
        enable_multilingual: bool = False,
        enable_diarization: bool = False,
        local_files_only: bool = False,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else DEFAULT_SSL_CHECKPOINT
        self.lrbe_path = Path(lrbe_path) if lrbe_path else DEFAULT_LRBE_PATH
        self.device = device
        self.use_calibration = bool(use_calibration)
        self.enable_lrbe = bool(enable_lrbe)
        self.enable_asr = bool(enable_asr)
        self.enable_multilingual = bool(enable_multilingual)
        self.enable_diarization = bool(enable_diarization)
        self.local_files_only = bool(local_files_only)
        self.language_override: Optional[str] = None

        self._predictor: Optional[SSLSpeechPredictor] = None
        self._lrbe: Optional[LRBERepairEstimator] = None

    def _predict_with_predictor(self, wav: np.ndarray, sample_rate: int, ac_vec: np.ndarray) -> Dict[str, Any]:
        assert self._predictor is not None
        fn = self._predictor.predict_waveform
        try:
            params = inspect.signature(fn).parameters
            if "precomputed_ac" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                return fn(wav, sample_rate=sample_rate, precomputed_ac=ac_vec)
        except (TypeError, ValueError):
            pass
        return fn(wav, sample_rate=sample_rate)

    def _ensure_loaded(self) -> None:
        if self._predictor is None:
            if not self.checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"Speech checkpoint not found: {self.checkpoint_path}. "
                    "English production release requires models/speech_emotion/v3_hybrid_best/hybrid_v3.pt; "
                    "to use an archived checkpoint, restore it via SPEECH_ARCHIVE_MANIFEST.json / RESTORE_INSTRUCTIONS.md."
                )
            self._predictor = SSLSpeechPredictor(
                checkpoint_path=self.checkpoint_path,
                device=self.device,
                use_calibration=self.use_calibration,
                local_files_only=self.local_files_only,
            )
        if self.enable_lrbe and self._lrbe is None and self.lrbe_path.is_file():
            self._lrbe = LRBERepairEstimator.load(self.lrbe_path)

    def _unavailable_response(
        self,
        reason: str,
        start_time: float,
        *,
        status: str = "unavailable",
        recommended_action: str = "DROP",
        language_id: Optional[str] = None,
        multilingual_info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return {
            "contract_version": CONTRACT_VERSION,
            "speech_availability_status": status,
            "speech_available": False,
            "emotion_labels": list(MELD_CLASS_NAMES),
            "predicted_emotion": None,
            "probabilities": None,
            "calibrated_confidence": None,
            "speech_embedding": None,
            "embedding_dim": 0,
            "acoustic_features": None,
            "audio_quality_score": 0.0,
            "reliability_score": 0.0,
            "original_speech_prediction": None,
            "enhanced_speech_prediction": None,
            "repair_benefit_estimate": None,
            "repair_decision": "dropped",
            "insufficient_evidence": True,
            "additional_speech_evidence_utility": 1.0,
            "estimated_processing_cost_ms": round((time.perf_counter() - start_time) * 1000.0, 3),
            "recommended_action": recommended_action,
            "decision_explanation": reason,
            "coaching_recommendations": ["Provide a valid non-silent 16 kHz WAV English audio file (>= 0.4s speech)."],
            "asr": None,
            "language_id": language_id,
            "multilingual_info": multilingual_info,
            "diarization": None,
        }

    def predict_file(
        self,
        audio_path: Union[str, Path],
        include_embedding: bool = True,
        enhance_backend: str = "auto",
    ) -> Dict[str, Any]:
        """Run end-to-end speech inference on a WAV file and return the fusion-ready contract."""
        started = time.perf_counter()
        path = Path(audio_path)
        waveform, meta = load_audio(path, target_sr=16000, mono=True, min_duration=0.05)
        if not meta.is_valid:
            return self._unavailable_response(f"Invalid audio ({meta.status}): {meta.reason}", started)
        return self.predict_waveform(
            waveform,
            sample_rate=meta.sample_rate,
            include_embedding=include_embedding,
            enhance_backend=enhance_backend,
        )

    def steps(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16000,
        include_embedding: bool = True,
        enhance_backend: str = "auto",
    ) -> Dict[str, Any]:
        """Run end-to-end English speech inference on an in-memory 1D mono float waveform."""
        started = time.perf_counter()
        norm_lang = (self.language_override or "").strip().lower()
        if norm_lang not in _ENGLISH_LANGUAGE_ALIASES:
            msg = (
                f"Unsupported language '{self.language_override}' in English-only production release. "
                "Supported production language: English ('en'). Experimental multilingual/code-mixed SER is archived."
            )
            return self._unavailable_response(
                msg,
                started,
                status="unsupported_language",
                recommended_action="ABSTAIN",
                language_id=norm_lang,
                multilingual_info={
                    "supported": False,
                    "status": "unsupported_language",
                    "requested_language": self.language_override,
                    "supported_languages": list(SUPPORTED_PRODUCTION_LANGUAGES),
                    "experimental_multilingual_archived": True,
                    "message": msg,
                },
            )
        arr = np.asarray(waveform, dtype=np.float32).ravel()
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            return self._unavailable_response("Empty or non-finite audio waveform.", started)
        # Remove significant DC offset from consumer microphones without perturbing zero-centered audio
        dc_mean = float(np.mean(arr))
        if abs(dc_mean) > 1e-4:
            arr = (arr - dc_mean).astype(np.float32)

        self._ensure_loaded()
        assert self._predictor is not None

        vad_orig = detect_voice_activity(arr, sample_rate=sample_rate, prefer_silero=False)
        quality = assess_audio_quality(arr, sample_rate=sample_rate, vad=vad_orig)
        ac_dict = extract_acoustic_features(arr, sample_rate=sample_rate, vad=vad_orig)
        ac_vec = np.array([ac_dict[k] for k in ACOUSTIC_FEATURE_NAMES], dtype=np.float32)
        orig_res = yield (arr, ac_vec)

        orig_summary = {
            "predicted_emotion": orig_res["predicted_label"],
            "probabilities": orig_res["probabilities"],
            "confidence": orig_res["confidence"],
            "entropy": orig_res["prediction_entropy"],
            "calibrated": orig_res["calibrated"],
        }

        chosen_res = orig_res
        enh_summary: Optional[Dict[str, Any]] = None
        repair_benefit: Optional[float] = None
        repair_decision = "not_needed"
        recommended_action = "RETAIN"
        explanation = "Clean/usable speech; retained original audio prediction."

        # Trigger enhancement + L-RBE evaluation when quality shows noise/reverb degradation or L-RBE is enabled
        should_check_repair = self.enable_lrbe and (
            quality.has_excessive_noise or quality.has_excessive_reverb or quality.audio_quality_score < 0.78
        )
        if should_check_repair and self._lrbe is not None:
            enh_wav, _enh_meta = enhance_speech_waveform(arr, sample_rate=sample_rate, backend=enhance_backend)
            vad_enh = detect_voice_activity(enh_wav, sample_rate=sample_rate, prefer_silero=False)
            q_enh = assess_audio_quality(enh_wav, sample_rate=sample_rate, vad=vad_enh)
            enh_ac = extract_acoustic_features(enh_wav, sample_rate=sample_rate, vad=vad_enh)
            enh_ac_vec = np.array([enh_ac[k] for k in ACOUSTIC_FEATURE_NAMES], dtype=np.float32)
            enh_res = yield (enh_wav, enh_ac_vec)
            enh_summary = {
                "predicted_emotion": enh_res["predicted_label"],
                "probabilities": enh_res["probabilities"],
                "confidence": enh_res["confidence"],
                "entropy": enh_res["prediction_entropy"],
                "calibrated": enh_res["calibrated"],
            }
            orig_p = np.array([orig_res["probabilities"][c] for c in MELD_CLASS_NAMES], dtype=np.float64)
            enh_p = np.array([enh_res["probabilities"][c] for c in MELD_CLASS_NAMES], dtype=np.float64)
            pair_feats = extract_lrbe_pair_features(
                arr,
                enh_wav,
                orig_p,
                enh_p,
                orig_res["embedding"],
                enh_res["embedding"],
                sample_rate=sample_rate,
                q_orig=quality,
                q_enh=q_enh,
                orig_ac=ac_dict,
                enh_ac=enh_ac,
            )
            if not all(k in pair_feats and np.isfinite(pair_feats[k]) for k in self._lrbe.feature_names): raise ValueError("L-RBE input mismatch")
            lrbe_dec = self._lrbe.decide(pair_feats)
            orig_res["pair"]=pair_feats
            repair_benefit = lrbe_dec["repair_benefit_estimate"]
            repair_decision = lrbe_dec["repair_decision"]
            recommended_action = lrbe_dec["recommended_action"]
            explanation = lrbe_dec["reason"]
            if lrbe_dec["use_enhanced"]:
                chosen_res = enh_res
        elif should_check_repair and self._lrbe is None:
            repair_decision = "lrbe_unavailable"

        # Reliability estimate: calibrated confidence penalized by normalized entropy and quality defects
        max_ent = math.log(len(MELD_CLASS_NAMES))
        norm_ent = float(np.clip(chosen_res["prediction_entropy"] / max(max_ent, 1e-8), 0.0, 1.0))
        conf = float(chosen_res["confidence"])
        reliability = float(
            np.clip(0.50 * conf + 0.30 * (1.0 - norm_ent) + 0.20 * quality.audio_quality_score, 0.0, 1.0)
        )

        # Insufficient evidence & ACER action overrides
        insufficient = bool(quality.has_insufficient_speech or quality.audio_quality_score < 0.15)
        add_utility = float(np.clip((1.0 - quality.audio_quality_score) * 0.6 + norm_ent * 0.4, 0.0, 1.0))

        if recommended_action != "DROP":
            if quality.audio_quality_score < 0.10 or (quality.is_clipped and quality.clipping_ratio > 0.15):
                recommended_action = "DROP"
                explanation = "Severe signal degradation/clipping; drop speech in fusion."
            elif insufficient:
                recommended_action = "ACQUIRE"
                explanation = "Insufficient active speech evidence; acquire cleaner/longer audio."
            elif conf < 0.30 and norm_ent > 0.90:
                recommended_action = "ABSTAIN"
                explanation = f"Low confidence ({conf:.2f}) and near-uniform entropy ({chosen_res['prediction_entropy']:.2f}); abstain."

        emb_out = chosen_res["embedding"].tolist() if include_embedding else None

        # Optional lazy modules (never loaded unless explicitly requested)
        asr_out = None
        lid_out: Optional[str] = "en"
        ml_out = None
        diar_out = None
        if self.enable_multilingual:
            ml_out = {
                "supported": False,
                "status": "experimental_feature_disabled",
                "requested_language": self.language_override or "auto",
                "supported_languages": list(SUPPORTED_PRODUCTION_LANGUAGES),
                "experimental_multilingual_archived": True,
                "message": (
                    "Experimental multilingual inference (Hindi, Kannada, Hinglish, Kanglish) is disabled "
                    "in the English-only production release; returning English-only WavLM v3.0 SER output."
                ),
            }
        if self.enable_asr:
            try:
                from speech_emotion.asr_emotion import transcribe_and_format

                asr_out = transcribe_and_format(
                    arr,
                    sample_rate=sample_rate,
                    emotion=chosen_res["predicted_label"],
                    confidence=conf,
                    language="en",
                )
                lid_out = asr_out.get("language_id") or "en"
            except Exception as exc:
                asr_out = {"available": False, "error": str(exc)}

        if self.enable_diarization:
            try:
                from speech_emotion.diarization import diarize_waveform

                diar_out = diarize_waveform(arr, sample_rate=sample_rate)
            except Exception as exc:
                diar_out = {"available": False, "error": str(exc)}

        cost_ms = (time.perf_counter() - started) * 1000.0
        status = "repaired" if repair_decision == "accepted_repair" else (
            "insufficient_evidence" if insufficient else ("degraded" if quality.defect_flags else "ok")
        )

        return {
            "contract_version": CONTRACT_VERSION,
            "speech_availability_status": status,
            "speech_available": recommended_action != "DROP",
            "model_identifier": chosen_res["model_identifier"],
            "acoustic_probabilities": orig_res["audio_only"],
            "semantic_probabilities": chosen_res["semantic"],
            "combined_probabilities": chosen_res["probabilities"] if chosen_res["semantic"] is not None else None,
            "acoustic_reliability": float(quality.audio_quality_score*max(orig_res["audio_only"].values())),
            "semantic_reliability": chosen_res["sem_rel"],
            "acoustic_embedding": orig_res["embedding"].tolist() if include_embedding else None,
            "preservation": {k:float(x) for k,x in orig_res.get("pair",{}).items() if "preservation" in k or "drift" in k or "correlation" in k},
            "english_transcript": chosen_res["transcript"] if self.return_text else None,
            "emotion_labels": list(MELD_CLASS_NAMES),
            "predicted_emotion": chosen_res["predicted_label"],
            "probabilities": chosen_res["probabilities"],
            "calibrated_confidence": round(conf, 6),
            "prediction_entropy": round(float(chosen_res["prediction_entropy"]), 6),
            "calibrated": bool(chosen_res["calibrated"]),
            "speech_embedding": emb_out,
            "embedding_dim": int(chosen_res["embedding_dim"]),
            "acoustic_features": {k: round(float(ac_dict[k]), 6) for k in ACOUSTIC_FEATURE_NAMES},
            "audio_quality_score": quality.audio_quality_score,
            "reliability_score": round(reliability, 6),
            "original_speech_prediction": orig_summary,
            "enhanced_speech_prediction": enh_summary,
            "repair_benefit_estimate": repair_benefit,
            "repair_decision": repair_decision,
            "insufficient_evidence": insufficient,
            "additional_speech_evidence_utility": round(add_utility, 6),
            "estimated_processing_cost_ms": round(cost_ms, 3),
            "recommended_action": recommended_action,
            "decision_explanation": explanation,
            "coaching_recommendations": quality.coaching_recommendations,
            "defect_flags": quality.defect_flags,
            "asr": asr_out,
            "language_id": lid_out,
            "multilingual_info": ml_out,
            "diarization": diar_out,
        }


    def predict_waveform(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16000,
        include_embedding: bool = True,
        enhance_backend: str = "auto",
    ) -> Dict[str, Any]:
        """Run end-to-end English speech inference on an in-memory 1D mono float waveform."""
        started = time.perf_counter()
        norm_lang = (self.language_override or "").strip().lower()
        if norm_lang not in _ENGLISH_LANGUAGE_ALIASES:
            msg = (
                f"Unsupported language '{self.language_override}' in English-only production release. "
                "Supported production language: English ('en'). Experimental multilingual/code-mixed SER is archived."
            )
            return self._unavailable_response(
                msg,
                started,
                status="unsupported_language",
                recommended_action="ABSTAIN",
                language_id=norm_lang,
                multilingual_info={
                    "supported": False,
                    "status": "unsupported_language",
                    "requested_language": self.language_override,
                    "supported_languages": list(SUPPORTED_PRODUCTION_LANGUAGES),
                    "experimental_multilingual_archived": True,
                    "message": msg,
                },
            )
        arr = np.asarray(waveform, dtype=np.float32).ravel()
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            return self._unavailable_response("Empty or non-finite audio waveform.", started)
        # Remove significant DC offset from consumer microphones without perturbing zero-centered audio
        dc_mean = float(np.mean(arr))
        if abs(dc_mean) > 1e-4:
            arr = (arr - dc_mean).astype(np.float32)

        self._ensure_loaded()
        assert self._predictor is not None

        vad_orig = detect_voice_activity(arr, sample_rate=sample_rate, prefer_silero=False)
        quality = assess_audio_quality(arr, sample_rate=sample_rate, vad=vad_orig)
        ac_dict = extract_acoustic_features(arr, sample_rate=sample_rate, vad=vad_orig)
        ac_vec = np.array([ac_dict[k] for k in ACOUSTIC_FEATURE_NAMES], dtype=np.float32)
        orig_res = self._predict_with_predictor(arr, sample_rate=sample_rate, ac_vec=ac_vec)

        orig_summary = {
            "predicted_emotion": orig_res["predicted_label"],
            "probabilities": orig_res["probabilities"],
            "confidence": orig_res["confidence"],
            "entropy": orig_res["prediction_entropy"],
            "calibrated": orig_res["calibrated"],
        }

        chosen_res = orig_res
        enh_summary: Optional[Dict[str, Any]] = None
        repair_benefit: Optional[float] = None
        repair_decision = "not_needed"
        recommended_action = "RETAIN"
        explanation = "Clean/usable speech; retained original audio prediction."

        # Trigger enhancement + L-RBE evaluation when quality shows noise/reverb degradation or L-RBE is enabled
        should_check_repair = self.enable_lrbe and (
            quality.has_excessive_noise or quality.has_excessive_reverb or quality.audio_quality_score < 0.78
        )
        if should_check_repair and self._lrbe is not None:
            enh_wav, _enh_meta = enhance_speech_waveform(arr, sample_rate=sample_rate, backend=enhance_backend)
            vad_enh = detect_voice_activity(enh_wav, sample_rate=sample_rate, prefer_silero=False)
            q_enh = assess_audio_quality(enh_wav, sample_rate=sample_rate, vad=vad_enh)
            enh_ac = extract_acoustic_features(enh_wav, sample_rate=sample_rate, vad=vad_enh)
            enh_ac_vec = np.array([enh_ac[k] for k in ACOUSTIC_FEATURE_NAMES], dtype=np.float32)
            enh_res = self._predict_with_predictor(enh_wav, sample_rate=sample_rate, ac_vec=enh_ac_vec)
            enh_summary = {
                "predicted_emotion": enh_res["predicted_label"],
                "probabilities": enh_res["probabilities"],
                "confidence": enh_res["confidence"],
                "entropy": enh_res["prediction_entropy"],
                "calibrated": enh_res["calibrated"],
            }
            orig_p = np.array([orig_res["probabilities"][c] for c in MELD_CLASS_NAMES], dtype=np.float64)
            enh_p = np.array([enh_res["probabilities"][c] for c in MELD_CLASS_NAMES], dtype=np.float64)
            pair_feats = extract_lrbe_pair_features(
                arr,
                enh_wav,
                orig_p,
                enh_p,
                orig_res["embedding"],
                enh_res["embedding"],
                sample_rate=sample_rate,
                q_orig=quality,
                q_enh=q_enh,
                orig_ac=ac_dict,
                enh_ac=enh_ac,
            )
            lrbe_dec = self._lrbe.decide(pair_feats)
            repair_benefit = lrbe_dec["repair_benefit_estimate"]
            repair_decision = lrbe_dec["repair_decision"]
            recommended_action = lrbe_dec["recommended_action"]
            explanation = lrbe_dec["reason"]
            if lrbe_dec["use_enhanced"]:
                chosen_res = enh_res
        elif should_check_repair and self._lrbe is None:
            repair_decision = "lrbe_unavailable"

        # Reliability estimate: calibrated confidence penalized by normalized entropy and quality defects
        max_ent = math.log(len(MELD_CLASS_NAMES))
        norm_ent = float(np.clip(chosen_res["prediction_entropy"] / max(max_ent, 1e-8), 0.0, 1.0))
        conf = float(chosen_res["confidence"])
        reliability = float(
            np.clip(0.50 * conf + 0.30 * (1.0 - norm_ent) + 0.20 * quality.audio_quality_score, 0.0, 1.0)
        )

        # Insufficient evidence & ACER action overrides
        insufficient = bool(quality.has_insufficient_speech or quality.audio_quality_score < 0.15)
        add_utility = float(np.clip((1.0 - quality.audio_quality_score) * 0.6 + norm_ent * 0.4, 0.0, 1.0))

        if recommended_action != "DROP":
            if quality.audio_quality_score < 0.10 or (quality.is_clipped and quality.clipping_ratio > 0.15):
                recommended_action = "DROP"
                explanation = "Severe signal degradation/clipping; drop speech in fusion."
            elif insufficient:
                recommended_action = "ACQUIRE"
                explanation = "Insufficient active speech evidence; acquire cleaner/longer audio."
            elif conf < 0.30 and norm_ent > 0.90:
                recommended_action = "ABSTAIN"
                explanation = f"Low confidence ({conf:.2f}) and near-uniform entropy ({chosen_res['prediction_entropy']:.2f}); abstain."

        emb_out = chosen_res["embedding"].tolist() if include_embedding else None

        # Optional lazy modules (never loaded unless explicitly requested)
        asr_out = None
        lid_out: Optional[str] = "en"
        ml_out = None
        diar_out = None
        if self.enable_multilingual:
            ml_out = {
                "supported": False,
                "status": "experimental_feature_disabled",
                "requested_language": self.language_override or "auto",
                "supported_languages": list(SUPPORTED_PRODUCTION_LANGUAGES),
                "experimental_multilingual_archived": True,
                "message": (
                    "Experimental multilingual inference (Hindi, Kannada, Hinglish, Kanglish) is disabled "
                    "in the English-only production release; returning English-only WavLM v3.0 SER output."
                ),
            }
        if self.enable_asr:
            try:
                from speech_emotion.asr_emotion import transcribe_and_format

                asr_out = transcribe_and_format(
                    arr,
                    sample_rate=sample_rate,
                    emotion=chosen_res["predicted_label"],
                    confidence=conf,
                    language="en",
                )
                lid_out = asr_out.get("language_id") or "en"
            except Exception as exc:
                asr_out = {"available": False, "error": str(exc)}

        if self.enable_diarization:
            try:
                from speech_emotion.diarization import diarize_waveform

                diar_out = diarize_waveform(arr, sample_rate=sample_rate)
            except Exception as exc:
                diar_out = {"available": False, "error": str(exc)}

        cost_ms = (time.perf_counter() - started) * 1000.0
        status = "repaired" if repair_decision == "accepted_repair" else (
            "insufficient_evidence" if insufficient else ("degraded" if quality.defect_flags else "ok")
        )

        return {
            "contract_version": CONTRACT_VERSION,
            "speech_availability_status": status,
            "speech_available": recommended_action != "DROP",
            "model_identifier": chosen_res["model_identifier"],
            "emotion_labels": list(MELD_CLASS_NAMES),
            "predicted_emotion": chosen_res["predicted_label"],
            "probabilities": chosen_res["probabilities"],
            "calibrated_confidence": round(conf, 6),
            "prediction_entropy": round(float(chosen_res["prediction_entropy"]), 6),
            "calibrated": bool(chosen_res["calibrated"]),
            "speech_embedding": emb_out,
            "embedding_dim": int(chosen_res["embedding_dim"]),
            "acoustic_features": {k: round(float(ac_dict[k]), 6) for k in ACOUSTIC_FEATURE_NAMES},
            "audio_quality_score": quality.audio_quality_score,
            "reliability_score": round(reliability, 6),
            "original_speech_prediction": orig_summary,
            "enhanced_speech_prediction": enh_summary,
            "repair_benefit_estimate": repair_benefit,
            "repair_decision": repair_decision,
            "insufficient_evidence": insufficient,
            "additional_speech_evidence_utility": round(add_utility, 6),
            "estimated_processing_cost_ms": round(cost_ms, 3),
            "recommended_action": recommended_action,
            "decision_explanation": explanation,
            "coaching_recommendations": quality.coaching_recommendations,
            "defect_flags": quality.defect_flags,
            "asr": asr_out,
            "language_id": lid_out,
            "multilingual_info": ml_out,
            "diarization": diar_out,
        }


def predict_speech(
    audio_path: Union[str, Path],
    checkpoint_path: Optional[Union[str, Path]] = None,
    lrbe_path: Optional[Union[str, Path]] = None,
    device: Optional[str] = None,
    include_embedding: bool = True,
) -> Dict[str, Any]:
    """Return a single speech prediction for fusion."""
    engine = SpeechEmotionEngine(
        checkpoint_path=checkpoint_path,
        lrbe_path=lrbe_path,
        device=device,
    )
    return engine.predict_file(audio_path, include_embedding=include_embedding)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Standalone Speech Emotion Inference (Fusion Handover)")
    parser.add_argument("audio_path", type=Path, help="Path to 16 kHz WAV file")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_SSL_CHECKPOINT)
    parser.add_argument("--lrbe", type=Path, default=DEFAULT_LRBE_PATH)
    parser.add_argument("--device", default=None, choices=["cpu", "cuda"])
    parser.add_argument("--no-embedding", action="store_true")
    parser.add_argument("--with-asr", action="store_true")
    parser.add_argument("--with-diarization", action="store_true")
    args = parser.parse_args()

    engine = SpeechEmotionEngine(
        checkpoint_path=args.checkpoint,
        lrbe_path=args.lrbe,
        device=args.device,
        enable_asr=args.with_asr,
        enable_diarization=args.with_diarization,
    )
    res = engine.predict_file(args.audio_path, include_embedding=not args.no_embedding)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
