"""Lets the web app use ``fusion`` in place of its rule-based engine, without changing the response format.

Same ``fuse(...)`` signature and result fields as ``api.multimodal_extension.ExtendedMultimodalFusionEngine``.
The app calls facial predictions ``video``; this package calls them ``face``. Not wired into the app by this file.

    engine = ReliabilityFusionEngine.load("fuser.json")   # written by compare_app_fusion
"""

from __future__ import annotations

import numpy as np

from api.fusion import FusionResult
from fusion.core import ReliabilityAwareFuser
from fusion.labels import MELD_LABELS

_APP_NAMES = {"text": "text", "audio": "audio", "face": "video"}


class ReliabilityFusionEngine:
    method = "reliability_aware_fusion_v1"

    def __init__(self, fuser: ReliabilityAwareFuser) -> None:
        self.fuser = fuser

    @classmethod
    def load(cls, path) -> "ReliabilityFusionEngine":
        return cls(ReliabilityAwareFuser.load(path))

    def fuse(self, text_probabilities=None, audio_probabilities=None, video_probabilities=None,
             audio_exclusion_reason=None, video_exclusion_reason=None, video_quality=None,
             text_exclusion_reason=None) -> FusionResult:
        given = {"text": text_probabilities, "audio": audio_probabilities, "face": video_probabilities}
        reasons = {"text": text_exclusion_reason, "audio": audio_exclusion_reason, "face": video_exclusion_reason}
        inputs = {m: (np.array([p[c] for c in MELD_LABELS], float) if isinstance(p, dict) else p)
                  for m, p in given.items()}
        r = self.fuser.fuse(inputs)
        if r.label is None or not np.isfinite(r.probs).all():
            raise ValueError("At least one valid modality (text, audio, or video) must be provided.")
        return FusionResult(
            predicted_emotion=r.label,
            probabilities={c: float(r.probs[i]) for i, c in enumerate(MELD_LABELS)},
            confidence=float(r.confidence),
            fusion_method=self.method,
            modalities_available={_APP_NAMES[m]: m in r.available for m in given},
            exclusion_reasons={_APP_NAMES[m]: None if m in r.available else (reasons[m] or r.status.get(m))
                               for m in given},
            modality_weights={_APP_NAMES[m]: float(r.weights.get(m, 0.0)) for m in given},
            rule_applied=r.method,
        )
