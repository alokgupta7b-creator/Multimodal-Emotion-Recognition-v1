"""Post-hoc logit calibration (temperature scaling & L2-regularized bias) for SER."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedGroupKFold

from speech_emotion.calibration_utils import LogitCalibration, apply_logit_calibration
from speech_emotion.model.label_mapping import MELD_CLASS_NAMES


def softmax_probs(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / np.sum(exp, axis=-1, keepdims=True)
    return probs


def compute_calibration_metrics(
    y_true_indices: np.ndarray,
    probs: np.ndarray,
    num_classes: int = 7,
) -> Dict[str, float]:
    """Compute NLL, multiclass Brier score, 10-bin ECE, and 15-bin ECE."""
    y = np.asarray(y_true_indices, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    p = np.clip(p, 1e-12, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    n = len(y)
    if n == 0:
        return {"nll": 0.0, "brier": 0.0, "ece_10": 0.0, "ece_15": 0.0}

    nll = float(-np.mean(np.log(p[np.arange(n), y])))
    one_hot = np.eye(num_classes, dtype=np.float64)[y]
    brier = float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))

    conf = np.max(p, axis=1)
    pred = np.argmax(p, axis=1)
    correct = (pred == y).astype(np.float64)

    def _ece(bins: int) -> float:
        edges = np.linspace(0.0, 1.0, bins + 1)
        ece = 0.0
        for b in range(bins):
            if b == 0:
                mask = (conf >= edges[b]) & (conf <= edges[b + 1])
            else:
                mask = (conf > edges[b]) & (conf <= edges[b + 1])
            if np.any(mask):
                ece += (float(np.sum(mask)) / n) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
        return float(ece)

    return {
        "nll": round(nll, 6),
        "brier": round(brier, 6),
        "ece_10": round(_ece(10), 6),
        "ece_15": round(_ece(15), 6),
    }


def _fit_temp_plus_l2_bias_single(
    logits: np.ndarray,
    y_true: np.ndarray,
    reg: float = 0.05,
) -> Tuple[float, np.ndarray]:
    k = logits.shape[1]

    def loss_fn(params: np.ndarray) -> float:
        log_t = float(params[0])
        temp = float(np.exp(np.clip(log_t, -2.0, 3.0)))
        bias = params[1:]
        scaled = (logits / temp) + bias
        shifted = scaled - np.max(scaled, axis=1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        nll = -float(np.mean(log_probs[np.arange(len(y_true)), y_true]))
        return nll + float(reg) * float(np.sum(bias ** 2))

    init = np.zeros(k + 1, dtype=np.float64)
    res = minimize(loss_fn, init, method="L-BFGS-B")
    temp = float(np.exp(np.clip(res.x[0], -2.0, 3.0)))
    bias = res.x[1:].astype(np.float64)
    # Center bias around zero for identifiability
    bias = bias - np.mean(bias)
    return temp, bias


def _fit_temp_only_single(logits: np.ndarray, y_true: np.ndarray) -> float:
    def loss_fn(params: np.ndarray) -> float:
        temp = float(np.exp(np.clip(float(params[0]), -2.0, 3.0)))
        scaled = logits / temp
        shifted = scaled - np.max(scaled, axis=1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        return -float(np.mean(log_probs[np.arange(len(y_true)), y_true]))

    res = minimize(loss_fn, np.zeros(1, dtype=np.float64), method="L-BFGS-B")
    return float(np.exp(np.clip(res.x[0], -2.0, 3.0)))


def fit_logit_calibration(
    cal_logits: np.ndarray,
    cal_y: np.ndarray,
    groups: Optional[np.ndarray] = None,
    reg_candidates: Sequence[float] = (0.05, 0.1, 0.25, 0.5, 1.0),
    classes: Sequence[str] = MELD_CLASS_NAMES,
    preserve_macro_f1: bool = True,
) -> Tuple[LogitCalibration, Dict[str, Any]]:
    """Fit post-hoc calibration (temp_only vs temp_plus_l2_bias) via grouped CV without collapsing Macro-F1."""
    from sklearn.metrics import f1_score

    logits = np.asarray(cal_logits, dtype=np.float64)
    y = np.asarray(cal_y, dtype=np.int64)
    k = logits.shape[1]

    best_method = "temp_only"
    best_reg: Optional[float] = None
    best_cv_nll = float("inf")

    if groups is not None and len(np.unique(groups)) >= 5:
        cv = StratifiedGroupKFold(n_splits=5)
        splits = list(cv.split(logits, y, groups))

        # Baseline candidate 1: pure temperature scaling (argmax / Macro-F1 invariant)
        oof_t_probs = np.zeros_like(logits)
        for tr_idx, va_idx in splits:
            t = _fit_temp_only_single(logits[tr_idx], y[tr_idx])
            oof_t_probs[va_idx] = softmax_probs(logits[va_idx] / t)
        t_metrics = compute_calibration_metrics(y, oof_t_probs, num_classes=k)
        t_mf1 = float(f1_score(y, np.argmax(oof_t_probs, axis=1), average="macro", zero_division=0))
        best_cv_nll = t_metrics["nll"]

        # Candidate 2: L2-regularized bias + temperature (only if it preserves Macro-F1)
        for reg in reg_candidates:
            oof_probs = np.zeros_like(logits)
            for tr_idx, va_idx in splits:
                t, b = _fit_temp_plus_l2_bias_single(logits[tr_idx], y[tr_idx], reg=float(reg))
                oof_probs[va_idx] = softmax_probs((logits[va_idx] / t) + b)
            metrics = compute_calibration_metrics(y, oof_probs, num_classes=k)
            mf1 = float(f1_score(y, np.argmax(oof_probs, axis=1), average="macro", zero_division=0))
            if preserve_macro_f1 and mf1 < t_mf1 - 0.005:
                continue
            if metrics["nll"] < best_cv_nll:
                best_cv_nll = metrics["nll"]
                best_method = "temp_plus_l2_bias"
                best_reg = float(reg)
    else:
        best_method = "temp_only"

    if best_method == "temp_only":
        temp = _fit_temp_only_single(logits, y)
        bias = np.zeros(k, dtype=np.float64)
    else:
        assert best_reg is not None
        temp, bias = _fit_temp_plus_l2_bias_single(logits, y, reg=best_reg)

    cal = LogitCalibration(temperature=temp, bias=bias, method=best_method)
    cal_probs = softmax_probs(apply_logit_calibration(logits, cal))
    fit_metrics = compute_calibration_metrics(y, cal_probs, num_classes=k)
    info = {
        "method": best_method,
        "selected_reg": best_reg,
        "cv_nll": best_cv_nll if best_cv_nll < float("inf") else None,
        "temperature": round(temp, 6),
        "bias": [round(float(x), 6) for x in bias],
        "classes": list(classes),
        "cal_fit_metrics": fit_metrics,
    }
    return cal, info


def save_calibration_json(path: Path, info: Dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return path
