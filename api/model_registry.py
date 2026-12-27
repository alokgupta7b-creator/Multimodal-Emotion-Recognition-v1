"""Startup-loaded predictor registry with idempotent loading and clean shutdown."""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from api.config import ApiSettings

logger = logging.getLogger("emotion_api.registry")


CLASS_NAMES = ("anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise")
DistilBertTextPredictor: Any | None = None
Wav2Vec2Predictor: Any | None = None
ResNetFacialEmotionPredictor: Any | None = None
FacialEmotionPredictor: Any | None = None


class CpuTextPredictor:
    model_identifier = "cpu-tfidf-logreg-fallback"
    architecture = "TF-IDF + Logistic Regression"
    calibrated = True

    def __init__(self, repository_root: Path) -> None:
        annotation = repository_root / "datasets" / "MELD" / "annotations" / "train_sent_emo.csv"
        if not annotation.is_file():
            raise FileNotFoundError(f"Text training annotations not found: {annotation}")
        frame = pd.read_csv(annotation).dropna(subset=["Utterance", "Emotion"]).copy()
        frame["Emotion"] = frame["Emotion"].astype(str).str.strip().str.lower()
        frame = frame[frame["Emotion"].isin(CLASS_NAMES)].copy()
        features = FeatureUnion([
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=40000, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), max_features=30000, min_df=2)),
        ])
        self.pipeline = Pipeline([
            ("features", features),
            ("classifier", LogisticRegression(max_iter=800, class_weight="balanced", C=1.0, random_state=42)),
        ])
        self.pipeline.fit(frame["Utterance"].astype(str), frame["Emotion"].astype(str))

    def predict(self, text: str) -> dict[str, Any]:
        probabilities = np.zeros(len(CLASS_NAMES), dtype=np.float64)
        model = self.pipeline
        source = model.predict_proba([str(text)])
        for source_index, label in enumerate(model.classes_):
            if label in CLASS_NAMES:
                probabilities[CLASS_NAMES.index(label)] = float(source[0, source_index])
        probabilities /= max(float(probabilities.sum()), 1e-12)
        index = int(probabilities.argmax())
        return {
            "predicted_label": CLASS_NAMES[index],
            "confidence": float(probabilities[index]),
            "probabilities": {label: float(probabilities[i]) for i, label in enumerate(CLASS_NAMES)},
        }


class FrozenWav2Vec2AudioPredictor:
    model_identifier = "wav2vec2-base-frozen-meld-head-v1"
    architecture = "Wav2Vec2-base embeddings + MELD-trained logistic head"
    calibrated = False

    def __init__(self, repository_root: Path, device: str = "cpu") -> None:
        import torch
        from transformers import AutoFeatureExtractor, Wav2Vec2Model

        model_path = (
            repository_root
            / "models"
            / "speech_emotion"
            / "wav2vec2_frozen_meld"
            / "linear_head.joblib"
        )
        if not model_path.is_file():
            raise FileNotFoundError(f"Validated Wav2Vec2 speech head not found: {model_path}")
        artifact = joblib.load(model_path)
        if not isinstance(artifact, dict) or not isinstance(artifact.get("pipeline"), Pipeline):
            raise ValueError("Wav2Vec2 speech head is not a compatible pipeline artifact.")
        self.pipeline = artifact["pipeline"]
        self.pipeline_classes = tuple(str(label).lower() for label in artifact.get("classes", ()))
        if set(self.pipeline_classes) != set(CLASS_NAMES):
            raise ValueError("Wav2Vec2 speech head does not contain all seven MELD labels.")
        classifier = self.pipeline.named_steps.get("classifier")
        if classifier is not None and not hasattr(classifier, "multi_class"):
            classifier.multi_class = "auto"
        backbone_path = Path(
            os.getenv("EMOTION_API_WAV2VEC2_BACKBONE", artifact.get("backbone_path", ""))
        )
        if not (backbone_path / "config.json").is_file():
            cache_root = (
                Path.home()
                / ".cache"
                / "huggingface"
                / "hub"
                / "models--facebook--wav2vec2-base"
                / "snapshots"
            )
            candidates = sorted(cache_root.glob("*/config.json"))
            if not candidates:
                raise FileNotFoundError(
                    "Local facebook/wav2vec2-base files are required. Set "
                    "EMOTION_API_WAV2VEC2_BACKBONE to their directory."
                )
            backbone_path = candidates[-1].parent
        self.torch = torch
        self.extractor = AutoFeatureExtractor.from_pretrained(
            backbone_path,
            local_files_only=True,
        )
        self.backbone = Wav2Vec2Model.from_pretrained(
            backbone_path,
            local_files_only=True,
        ).eval()
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested for Wav2Vec2 but is unavailable.")
        self.device = torch.device(device)
        self.backbone.to(self.device)
        self.default_pooling = "masked_mean_and_standard_deviation"

    def predict_file(self, audio_path: Path) -> dict[str, Any]:
        from speech_emotion.audio_loader import load_audio
        from speech_emotion.wav2vec2_model import preprocess_speech_waveform

        waveform, metadata = load_audio(
            file_path=Path(audio_path),
            target_sr=16000,
            min_duration=0.1,
            max_duration=60.0,
        )
        if not metadata.is_valid:
            raise ValueError(f"Cannot predict from invalid audio: {metadata.status} ({metadata.reason})")
        processed, preprocessing = preprocess_speech_waveform(
            waveform,
            sample_rate=16000,
            max_seconds=8.0,
            trim_silence=True,
        )
        if processed.size == 0:
            raise ValueError("Audio became empty after speech preprocessing.")
        processed_length = processed.size
        bucket_samples = min(
            8 * 16000,
            max(16000, int(np.ceil(processed_length / 16000)) * 16000),
        )
        model_input = np.pad(processed, (0, bucket_samples - processed_length))
        inputs = self.extractor(
            model_input,
            sampling_rate=16000,
            return_attention_mask=True,
            return_tensors="pt",
        )
        inputs = {name: value.to(self.device) for name, value in inputs.items()}
        with self.torch.inference_mode():
            hidden = self.backbone(**inputs).last_hidden_state
        lengths = self.backbone._get_feat_extract_output_lengths(
            self.torch.tensor([processed_length], device=self.device)
        ).clamp(max=hidden.shape[1])
        mask = self.torch.arange(hidden.shape[1], device=self.device)[None, :] < lengths[:, None]
        expanded_mask = mask.unsqueeze(-1)
        counts = lengths.clamp(min=1).unsqueeze(-1)
        means = (hidden * expanded_mask).sum(dim=1) / counts
        variances = (((hidden - means[:, None, :]) ** 2) * expanded_mask).sum(dim=1) / counts
        features = self.torch.cat(
            [means, variances.clamp(min=1e-8).sqrt()],
            dim=-1,
        ).cpu().numpy()

        source_probabilities = np.asarray(
            self.pipeline.predict_proba(features)[0],
            dtype=np.float64,
        )
        classifier = self.pipeline.named_steps.get("classifier")
        model_classes = [
            str(label).strip().lower()
            for label in list(getattr(classifier, "classes_", []))
        ]
        probabilities = np.zeros(len(CLASS_NAMES), dtype=np.float64)
        for source_index, label in enumerate(model_classes):
            if label in CLASS_NAMES:
                probabilities[CLASS_NAMES.index(label)] = float(source_probabilities[source_index])
        if probabilities.sum() <= 0:
            raise RuntimeError("Wav2Vec2 head returned no probability mass for canonical labels.")
        probabilities /= probabilities.sum()
        index = int(probabilities.argmax())

        duration = float(metadata.duration_seconds)
        rms = float(np.sqrt(np.mean(np.square(waveform), dtype=np.float64))) if waveform.size else 0.0
        rms_db = float(20.0 * np.log10(max(rms, 1e-8)))
        clipped = float(np.mean(np.abs(waveform) >= 0.99)) if waveform.size else 1.0
        active = float(np.mean(np.abs(waveform) >= 0.01)) if waveform.size else 0.0
        insufficient = bool(duration < 0.4 or rms_db < -60.0 or active < 0.05)

        return {
            "predicted_label": CLASS_NAMES[index],
            "confidence": float(probabilities[index]),
            "probabilities": {label: float(probabilities[i]) for i, label in enumerate(CLASS_NAMES)},
            "audio_duration_s": duration,
            "processed_duration_s": float(preprocessing["processed_duration_s"]),
            "trimmed_silence_s": float(preprocessing["trimmed_silence_s"]),
            "audio_rms_db": rms_db,
            "low_volume_warning": 1.0 if rms_db < -40.0 else 0.0,
            "audio_quality_score": float(max(0.0, 1.0 - clipped - (1.0 if insufficient else 0.0))),
            "estimated_snr_db": float(max(0.0, rms_db + 60.0)),
            "clipping_ratio": clipped,
            "speech_duration_s": duration * active,
            "speech_ratio": active,
            "has_insufficient_speech": 1.0 if insufficient else 0.0,
        }


class CpuVideoPredictor:
    model_identifier = "cpu-opencv-face-fallback"
    architecture = "Haar face detection + perceptual expression heuristic"
    calibrated = False
    default_pooling = "haar_temporal_mean"

    def __init__(self) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(cascade_path)
        if self.detector.empty():
            raise RuntimeError("OpenCV Haar cascade could not be loaded.")

    def predict_video(
        self,
        video_path: Path,
        max_video_seconds: float | None = None,
        use_sequential_grab: bool = False,
    ) -> dict[str, Any]:
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise ValueError("Could not open the uploaded video.")

        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            frame_count = 1
        indices = np.linspace(0, max(frame_count - 1, 0), 8)
        faces_found = 0
        confidences = []
        feature_scores = {"brightness": [], "contrast": [], "edge": []}

        for frame_index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = capture.read()
            if not ok:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            detections = self.detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
            if len(detections) == 0:
                continue
            faces_found += 1
            x, y, w, h = max(detections, key=lambda item: int(item[2] * item[3]))
            face = gray[y:y+h, x:x+w]
            if face.size == 0:
                continue
            confidences.append(float(min(1.0, max(0.0, 0.45 + (w * h) / max(gray.size, 1)))))
            feature_scores["brightness"].append(float(np.mean(face) / 255.0))
            feature_scores["contrast"].append(float(np.std(face) / 128.0))
            feature_scores["edge"].append(float(np.mean(cv2.Laplacian(face, cv2.CV_32F)) / 255.0))
        capture.release()

        if faces_found == 0:
            raise ValueError("No detectable face was found in the uploaded video.")

        mean_brightness = float(np.mean(feature_scores["brightness"]))
        mean_contrast = float(np.mean(feature_scores["contrast"]))
        mean_edge = float(np.mean(feature_scores["edge"]))
        logits = np.array([
            mean_contrast + abs(mean_edge),
            max(0.0, 0.35 - mean_brightness),
            abs(mean_edge) * 0.8,
            mean_brightness * 0.7 + mean_contrast * 0.2,
            0.85 - mean_contrast * 0.3,
            max(0.0, 0.45 - mean_brightness),
            mean_contrast * 0.9,
        ], dtype=np.float64)
        logits = np.exp(logits - logits.max())
        probabilities = logits / logits.sum()
        index = int(probabilities.argmax())
        entropy = float(-(probabilities * np.log(np.maximum(probabilities, 1e-12))).sum())
        return {
            "predicted_label": CLASS_NAMES[index],
            "confidence": float(probabilities[index]),
            "probabilities": {label: float(probabilities[i]) for i, label in enumerate(CLASS_NAMES)},
            "num_faces": faces_found,
            "num_sampled_frames": 8,
            "face_detection_coverage": float(faces_found / 8.0),
            "prediction_entropy": entropy,
            "mean_face_detection_confidence": float(np.mean(confidences)),
            "mean_face_sharpness": float(max(0.0, min(1.0, mean_contrast))),
            "mean_face_brightness": mean_brightness,
        }


@dataclass
class LoadedModel:
    predictor: Any | None
    identifier: str | None
    device: str | None
    error: str | None = None
    architecture: str | None = None
    checkpoint_sha256: str | None = None
    active_role: str | None = None
    preprocessing: str | None = None
    pooling_method: str | None = None
    load_ms: float | None = None
    calibrated: bool | None = None


class ModelRegistry:
    def __init__(self, settings: ApiSettings) -> None:
        self.settings = settings
        self.models: dict[str, LoadedModel] = {}
        self._lock = threading.RLock()
        self._locks: dict[str, threading.RLock] = {
            "text": threading.RLock(),
            "audio": threading.RLock(),
            "video": threading.RLock(),
        }
        self._loaded = False
        self.load_duration_ms: float | None = None

    def missing_model_paths(self) -> dict[str, str]:
        """Return modality keys whose expected checkpoint files or directories do not exist."""
        missing: dict[str, str] = {}
        if self.settings.text_model_dir is None or not self.settings.text_model_dir.is_dir():
            missing["text"] = str(self.settings.text_model_dir)
        if self.settings.audio_model_dir is None or not self.settings.audio_model_dir.is_dir():
            missing["audio"] = str(self.settings.audio_model_dir)
        if self.settings.facial_backend == "legacy_cnn":
            if self.settings.legacy_video_model_path is None or not self.settings.legacy_video_model_path.is_file():
                missing["video"] = str(self.settings.legacy_video_model_path)
        else:
            primary_ok = self.settings.video_model_path is not None and self.settings.video_model_path.is_file()
            fallback_ok = (
                self.settings.video_fallback_model_path is not None
                and self.settings.video_fallback_model_path.is_file()
            )
            if not primary_ok and not fallback_ok:
                missing["video"] = str(self.settings.video_model_path)
        return missing

    @staticmethod
    def _calibration_kwargs(factory: Any, *, use_calibration: bool, calibration_path: Any) -> dict[str, Any]:
        import inspect

        try:
            params = inspect.signature(factory).parameters
        except (TypeError, ValueError):
            return {}
        accepts_var_kw = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values())
        kwargs: dict[str, Any] = {}
        if accepts_var_kw or "calibration_path" in params:
            kwargs["calibration_path"] = calibration_path
        if accepts_var_kw or "use_calibration" in params:
            kwargs["use_calibration"] = use_calibration
        return kwargs

    def _build_audio_predictor(self, device: str) -> Any:
        assert self.settings.audio_model_dir is not None
        if Wav2Vec2Predictor is not None:
            extra_kwargs = self._calibration_kwargs(
                Wav2Vec2Predictor,
                use_calibration=self.settings.use_speech_calibration,
                calibration_path=self.settings.speech_calibration_path,
            )
            return Wav2Vec2Predictor(
                self.settings.audio_model_dir,
                device=device,
                **extra_kwargs,
            )
        if self.settings.audio_model_dir.is_dir():
            try:
                from speech_emotion.wav2vec2_model import Wav2Vec2Predictor as predictor_factory
                extra_kwargs = self._calibration_kwargs(
                    predictor_factory,
                    use_calibration=self.settings.use_speech_calibration,
                    calibration_path=self.settings.speech_calibration_path,
                )
                return predictor_factory(self.settings.audio_model_dir, device=device, **extra_kwargs)
            except (ImportError, OSError, RuntimeError, ValueError):
                logger.warning("Fine-tuned Wav2Vec2 unavailable; using the validated frozen-backbone speech head.")
        return FrozenWav2Vec2AudioPredictor(self.settings.repository_root, device=device)

    def _build_video_predictor(self, device: str) -> Any:
        if self.settings.facial_backend == "legacy_cnn":
            assert self.settings.legacy_video_model_path is not None
            if FacialEmotionPredictor is not None:
                return FacialEmotionPredictor(self.settings.legacy_video_model_path, device=device)
            if self.settings.legacy_video_model_path.is_file():
                try:
                    from facial_emotion.model import FacialEmotionPredictor as predictor_factory
                    return predictor_factory(self.settings.legacy_video_model_path, device=device)
                except (ImportError, OSError, RuntimeError, ValueError):
                    logger.warning("Legacy facial backend unavailable; using CPU OpenCV facial fallback.")
            return CpuVideoPredictor()
        assert self.settings.video_model_path is not None
        assert self.settings.video_fallback_model_path is not None
        if (
            ResNetFacialEmotionPredictor is not None
            or self.settings.video_model_path.is_file()
            or self.settings.video_fallback_model_path.is_file()
        ):
            try:
                predictor_factory = ResNetFacialEmotionPredictor
                if predictor_factory is None:
                    from facial_emotion.resnet_predictor import ResNetFacialEmotionPredictor as predictor_factory
                extra_kwargs = self._calibration_kwargs(
                    predictor_factory,
                    use_calibration=self.settings.use_facial_calibration,
                    calibration_path=self.settings.facial_calibration_path,
                )
                return predictor_factory(
                    model_path=self.settings.video_model_path,
                    expected_sha256=self.settings.video_model_sha256,
                    fallback_model_path=self.settings.video_fallback_model_path,
                    fallback_expected_sha256=self.settings.video_fallback_sha256,
                    device=device,
                    strict_fp32=self.settings.facial_strict_fp32,
                    default_pooling=self.settings.facial_pooling,
                    **extra_kwargs,
                )
            except (ImportError, OSError, RuntimeError, ValueError):
                logger.warning("Heavy ResNet facial backend unavailable; using CPU OpenCV facial fallback.")
        return CpuVideoPredictor()

    def load(self, force: bool = False) -> None:
        with self._lock:
            if self._loaded and not force:
                return
            started_all = time.perf_counter()
            device = self.settings.selected_device()
            assert self.settings.text_model_dir is not None
            assert self.settings.audio_model_dir is not None

            def build_text_predictor() -> Any:
                predictor_factory = DistilBertTextPredictor
                if predictor_factory is not None:
                    return predictor_factory(self.settings.text_model_dir, device=device)
                if self.settings.text_model_dir.is_dir():
                    try:
                        from text_emotion.distilbert_model import DistilBertTextPredictor as predictor_factory
                        return predictor_factory(self.settings.text_model_dir, device=device)
                    except (ImportError, OSError, RuntimeError, ValueError):
                        logger.warning("Heavy DistilBERT unavailable; using CPU text fallback.")
                return CpuTextPredictor(self.settings.repository_root)

            loaders = {
                "text": build_text_predictor,
                "audio": lambda: self._build_audio_predictor(device),
                "video": lambda: self._build_video_predictor(device),
            }
            for modality, loader in loaders.items():
                started_mod = time.perf_counter()
                try:
                    predictor = loader()
                    elapsed_ms = (time.perf_counter() - started_mod) * 1000.0
                    identifier = getattr(predictor, "model_identifier", predictor.__class__.__name__)
                    self.models[modality] = LoadedModel(
                        predictor=predictor,
                        identifier=str(identifier),
                        device=device,
                        architecture=getattr(predictor, "architecture", None),
                        checkpoint_sha256=getattr(predictor, "checkpoint_sha256", None),
                        active_role=getattr(predictor, "active_role", None),
                        preprocessing="imagenet_rgb_96x96" if hasattr(predictor, "checkpoint_sha256") else None,
                        pooling_method=getattr(predictor, "default_pooling", None),
                        load_ms=round(elapsed_ms, 2),
                        calibrated=bool(getattr(predictor, "calibration", None) is not None),
                    )
                    logger.info("Loaded %s model on device=%s in %.1f ms", modality, device, elapsed_ms)
                except (FileNotFoundError, ImportError, OSError, RuntimeError, ValueError) as exc:
                    elapsed_ms = (time.perf_counter() - started_mod) * 1000.0
                    logger.error("Failed loading %s model (%s): %s", modality, type(exc).__name__, exc)
                    self.models[modality] = LoadedModel(None, None, device, str(exc), load_ms=round(elapsed_ms, 2))
            self.load_duration_ms = round((time.perf_counter() - started_all) * 1000.0, 2)
            self._loaded = True

    def unload(self) -> None:
        """Release model references cleanly during application shutdown."""
        with self._lock:
            self.models.clear()
            self._loaded = False
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except (ImportError, OSError, RuntimeError):
            pass

    def all_loaded(self) -> bool:
        return bool(self.models) and all(item.predictor is not None for item in self.models.values())

    def status(self) -> dict[str, Any]:
        return {
            modality: {
                "loaded": item.predictor is not None,
                "model_identifier": item.identifier,
                "device": item.device,
                "error": item.error,
                "architecture": item.architecture,
                "checkpoint_sha256": item.checkpoint_sha256,
                "active_role": item.active_role,
                "preprocessing": item.preprocessing,
                "pooling_method": item.pooling_method,
                "calibrated": item.calibrated,
            }
            for modality, item in self.models.items()
        }

    def require(self, modality: str) -> Any:
        item = self.models.get(modality)
        if item is None or item.predictor is None:
            raise RuntimeError(f"{modality} model is unavailable.")
        return item.predictor

    def predict(self, modality: str, *args: Any, **kwargs: Any) -> Any:
        lock = self._locks.get(modality, self._lock)
        with lock:
            predictor = self.require(modality)
            if modality == "text":
                return predictor.predict(*args, **kwargs)
            if modality == "audio":
                return predictor.predict_file(*args, **kwargs)
            return predictor.predict_video(*args, **kwargs)
