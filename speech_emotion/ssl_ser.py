"""Self-Supervised Speech Emotion Recognition (WavLM / HuBERT / Wav2Vec2 / XLS-R).

Supports:
1. Unpadded (bs=1) mask-aware temporal pooling (mean + std statistics) so zero-padding
   never distorts GroupNorm feature extractors.
2. Disk-cached SSL embeddings + 36-dim acoustic descriptors for rapid head sweeps.
3. Three comparable architectures on identical splits:
   - `ssl_only`: SSL pooled embedding -> regularized MLP/linear classifier
   - `acoustic_only`: 36-dim acoustic/prosody features -> classifier
   - `ssl_plus_acoustic`: standardized SSL embedding + standardized acoustic features -> fusion head
4. Imbalance losses (class-weighted CE, logit-adjusted CE, focal loss), early stopping,
   checkpoint resumption, and lightweight partial transformer fine-tuning within 4 GB VRAM.
"""

from __future__ import annotations

import dataclasses
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from speech_emotion.assets import ASSET_ROOT
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from speech_emotion.calibration_utils import apply_logit_calibration, load_logit_calibration, resolve_calibration_path
from speech_emotion.acoustics import ACOUSTIC_FEATURE_DIM, extract_acoustic_vector
from speech_emotion.audio_loader import load_audio
from speech_emotion.model.label_mapping import MELD_CLASS_NAMES, NUM_MELD_CLASSES
from speech_emotion.training.calibration import fit_logit_calibration, save_calibration_json, softmax_probs
from speech_emotion.training.metrics import compute_metrics
from speech_emotion.wav2vec2_model import preprocess_speech_waveform


@dataclasses.dataclass(frozen=True)
class SSLModelConfig:
    backbone_id: str = "microsoft/wavlm-base-plus"
    architecture: str = "ssl_plus_acoustic"  # 'ssl_only', 'acoustic_only', 'ssl_plus_acoustic'
    pooling: str = "mean_std"  # 'mean' or 'mean_std'
    hidden_dim: int = 256
    dropout: float = 0.30
    loss_type: str = "logit_adjusted"  # 'logit_adjusted', 'weighted_ce', 'focal', 'ce'
    tau: float = 0.45
    label_smoothing: float = 0.03
    focal_gamma: float = 2.0
    balanced_sampling: bool = False
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    epochs: int = 40
    patience: int = 8
    batch_size: int = 64
    seed: int = 42


def seed_everything(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FocalCELoss(nn.Module):
    def __init__(self, alpha: Optional[torch.Tensor] = None, gamma: float = 2.0) -> None:
        super().__init__()
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        focal = ((1.0 - pt).clamp(min=0.0) ** self.gamma) * (-log_pt)
        if self.alpha is not None:
            w = self.alpha.to(logits.device)[targets]
            focal = focal * w
        return focal.mean()


class LogitAdjustedLoss(nn.Module):
    def __init__(self, class_priors: np.ndarray, tau: float = 0.45, label_smoothing: float = 0.03) -> None:
        super().__init__()
        log_p = torch.log(torch.tensor(np.clip(class_priors, 1e-8, 1.0), dtype=torch.float32))
        self.register_buffer("adjustment", float(tau) * log_p)
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits + self.adjustment.to(logits.device), targets, label_smoothing=self.label_smoothing)


class SpeechHeadClassifier(nn.Module):
    """Lightweight classification head supporting SSL-only, acoustic-only, or fused inputs."""

    def __init__(
        self,
        ssl_dim: int,
        acoustic_dim: int,
        architecture: str = "ssl_plus_acoustic",
        hidden_dim: int = 256,
        dropout: float = 0.30,
        num_classes: int = NUM_MELD_CLASSES,
    ) -> None:
        super().__init__()
        self.architecture = architecture
        self.ssl_dim = int(ssl_dim)
        self.acoustic_dim = int(acoustic_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout_p = float(dropout)
        self.num_classes = int(num_classes)

        if architecture == "ssl_only":
            in_dim = ssl_dim
            self.acoustic_proj = None
            self.ssl_proj = nn.Sequential(
                nn.LayerNorm(ssl_dim),
                nn.Dropout(dropout),
                nn.Linear(ssl_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            head_in = hidden_dim
        elif architecture == "acoustic_only":
            in_dim = acoustic_dim
            self.ssl_proj = None
            self.acoustic_proj = nn.Sequential(
                nn.LayerNorm(acoustic_dim),
                nn.Linear(acoustic_dim, max(64, hidden_dim // 2)),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            head_in = max(64, hidden_dim // 2)
        elif architecture == "ssl_plus_acoustic":
            in_dim = ssl_dim + acoustic_dim
            ac_hidden = max(48, hidden_dim // 4)
            self.ssl_proj = nn.Sequential(
                nn.LayerNorm(ssl_dim),
                nn.Dropout(dropout),
                nn.Linear(ssl_dim, hidden_dim),
                nn.GELU(),
            )
            self.acoustic_proj = nn.Sequential(
                nn.LayerNorm(acoustic_dim),
                nn.Linear(acoustic_dim, ac_hidden),
                nn.GELU(),
            )
            self.fusion_norm = nn.Sequential(
                nn.LayerNorm(hidden_dim + ac_hidden),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim + ac_hidden, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
            )
            head_in = hidden_dim
        else:
            raise ValueError(f"Unsupported architecture: {architecture!r}")

        self.in_dim = in_dim
        self.classifier = nn.Linear(head_in, num_classes)

    def encode_features(
        self,
        ssl_x: Optional[torch.Tensor] = None,
        acoustic_x: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.architecture == "ssl_only":
            assert ssl_x is not None and self.ssl_proj is not None
            return self.ssl_proj(ssl_x)
        if self.architecture == "acoustic_only":
            assert acoustic_x is not None and self.acoustic_proj is not None
            return self.acoustic_proj(acoustic_x)
        assert ssl_x is not None and acoustic_x is not None
        assert self.ssl_proj is not None and self.acoustic_proj is not None
        h_s = self.ssl_proj(ssl_x)
        h_a = self.acoustic_proj(acoustic_x)
        return self.fusion_norm(torch.cat([h_s, h_a], dim=-1))

    def forward(
        self,
        ssl_x: Optional[torch.Tensor] = None,
        acoustic_x: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.encode_features(ssl_x=ssl_x, acoustic_x=acoustic_x)
        return self.classifier(h)


class Weighted13LayerHead(nn.Module):
    """Learnable weighted 13-layer WavLM linear head preserving the 1536-dim public embedding contract."""

    def __init__(
        self,
        num_layers: int = 13,
        ssl_dim: int = 1536,
        acoustic_dim: int = ACOUSTIC_FEATURE_DIM,
        dropout: float = 0.35,
        fixed_layer: Optional[int] = None,
        num_classes: int = NUM_MELD_CLASSES,
    ) -> None:
        super().__init__()
        self.fixed_layer = fixed_layer
        self.layer_logits = nn.Parameter(torch.zeros(num_layers))
        self.register_buffer("layer_mean", torch.zeros(num_layers, ssl_dim))
        self.register_buffer("layer_std", torch.ones(num_layers, ssl_dim))
        self.register_buffer("ac_mean", torch.zeros(acoustic_dim))
        self.register_buffer("ac_std", torch.ones(acoustic_dim))
        self.in_drop = nn.Dropout(dropout)
        self.net = nn.Linear(ssl_dim, num_classes)

    def pool_layers(self, layers_13: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        normed = (layers_13 - self.layer_mean.unsqueeze(0)) / self.layer_std.unsqueeze(0)
        if self.fixed_layer is not None:
            weights = torch.zeros(layers_13.size(1), device=layers_13.device)
            weights[self.fixed_layer] = 1.0
        else:
            weights = torch.softmax(self.layer_logits, dim=0)
        emb_norm = torch.einsum("l,bld->bd", weights, normed)
        emb_raw = torch.einsum("l,bld->bd", weights, layers_13)
        return emb_norm, emb_raw

    def forward(self, layers_13: torch.Tensor, acoustic: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        emb_norm, emb_raw = self.pool_layers(layers_13)
        x = self.in_drop(emb_norm)
        return self.net(x), x, emb_raw


class Weighted13LayerResidualAdapter(nn.Module):
    """Lightweight target-language bottleneck residual adapter over frozen 13-layer WavLM features."""

    def __init__(
        self,
        num_layers: int = 13,
        ssl_dim: int = 1536,
        acoustic_dim: int = ACOUSTIC_FEATURE_DIM,
        bottleneck_dim: int = 128,
        dropout: float = 0.35,
        num_classes: int = NUM_MELD_CLASSES,
    ) -> None:
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(num_layers))
        self.register_buffer("layer_mean", torch.zeros(num_layers, ssl_dim))
        self.register_buffer("layer_std", torch.ones(num_layers, ssl_dim))
        self.register_buffer("ac_mean", torch.zeros(acoustic_dim))
        self.register_buffer("ac_std", torch.ones(acoustic_dim))
        self.in_drop = nn.Dropout(dropout)
        self.adapter = nn.Sequential(
            nn.LayerNorm(ssl_dim),
            nn.Linear(ssl_dim, bottleneck_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_dim, ssl_dim),
        )
        self.net = nn.Linear(ssl_dim, num_classes)

    def pool_layers(self, layers_13: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        normed = (layers_13 - self.layer_mean.unsqueeze(0)) / self.layer_std.unsqueeze(0)
        weights = torch.softmax(self.layer_logits, dim=0)
        emb_norm = torch.einsum("l,bld->bd", weights, normed)
        emb_raw = torch.einsum("l,bld->bd", weights, layers_13)
        return emb_norm, emb_raw

    def forward(self, layers_13: torch.Tensor, acoustic: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        emb_norm, emb_raw = self.pool_layers(layers_13)
        adapted = emb_norm + 0.5 * self.adapter(self.in_drop(emb_norm))
        return self.net(self.in_drop(adapted)), adapted, emb_raw


def load_ssl_backbone(backbone_id: str, device: torch.device, local_files_only: bool = False):
    """Load frozen HuggingFace speech encoder (WavLM / HuBERT / Wav2Vec2 / XLS-R) + feature extractor."""
    from transformers import AutoFeatureExtractor, AutoModel

    backbone_id = str(ASSET_ROOT/"microsoft--wavlm-base-plus")
    extractor = AutoFeatureExtractor.from_pretrained(backbone_id, local_files_only=local_files_only)
    model = AutoModel.from_pretrained(backbone_id, local_files_only=local_files_only)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(device)
    return extractor, model


@torch.no_grad()
def extract_ssl_embedding_from_waveform(
    waveform: np.ndarray,
    extractor: Any,
    backbone: nn.Module,
    device: torch.device,
    sample_rate: int = 16000,
    max_seconds: float = 8.0,
    pooling: str = "mean_std",
    use_amp: bool = True,
) -> np.ndarray:
    """Extract unpadded (bs=1) mask-aware pooled embedding from a single waveform."""
    processed, _ = preprocess_speech_waveform(
        waveform, sample_rate=sample_rate, max_seconds=max_seconds, trim_silence=True
    )
    # Pad tiny signals to at least 4800 samples (0.3s) so conv stack never errors
    if len(processed) < 4800:
        processed = np.pad(processed, (0, 4800 - len(processed)))
    if type(extractor).__name__ == "Wav2Vec2FeatureExtractor" and getattr(extractor, "do_normalize", True):
        t = torch.from_numpy(processed).to(device=device, dtype=torch.float32)
        t = (t - t.mean()) / torch.sqrt(t.var(unbiased=False) + 1e-7)
        inp = {"input_values": t.unsqueeze(0)}
    else:
        inputs = extractor(processed, sampling_rate=sample_rate, return_attention_mask=True, return_tensors="pt")
        inp = {k: v.to(device) for k, v in inputs.items()}
    amp = bool(use_amp and device.type == "cuda")
    with torch.amp.autocast("cuda", enabled=amp):
        out = backbone(**inp).last_hidden_state  # (1, T, D)
    hidden = out[0].float()
    if pooling == "mean_std":
        mean = hidden.mean(dim=0)
        std = hidden.std(dim=0, unbiased=False) if hidden.size(0) > 1 else torch.zeros_like(mean)
        emb = torch.cat([mean, std], dim=0)
    else:
        emb = hidden.mean(dim=0)
    vec = emb.detach().cpu().numpy().astype(np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def extract_and_cache_dataset_features(
    records: Sequence[Dict[str, Any]],
    cache_path: Path,
    backbone_id: str,
    device: torch.device,
    extract_acoustics: bool = True,
    acoustic_cache_path: Optional[Path] = None,
    max_seconds: float = 8.0,
    pooling: str = "mean_std",
    local_files_only: bool = False,
) -> Dict[str, np.ndarray]:
    """Stream audio clips, extract unpadded SSL embeddings + acoustic features, and cache to .npz."""
    cache_path = Path(cache_path)
    if cache_path.is_file():
        data = np.load(cache_path, allow_pickle=False)
        return {k: data[k] for k in data.files}

    ac_lookup: Dict[str, np.ndarray] = {}
    if extract_acoustics and acoustic_cache_path is not None and Path(acoustic_cache_path).is_file():
        ac_npz = np.load(acoustic_cache_path, allow_pickle=False)
        for sid, vec in zip(ac_npz["sample_ids"], ac_npz["acoustic"]):
            ac_lookup[str(sid)] = vec

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = cache_path.with_suffix(".partial.npz")
    ssl_list: List[np.ndarray] = []
    ac_list: List[np.ndarray] = []
    labels: List[int] = []
    sample_ids: List[str] = []
    dialogue_ids: List[int] = []
    skipped = 0
    start_idx = 0

    if partial_path.is_file():
        with np.load(partial_path, allow_pickle=False) as part:
            start_idx = int(part["processed_count"][0])
            skipped = int(part["skipped"][0])
            if len(part["labels"]) > 0:
                ssl_list.extend(list(part["ssl"]))
                ac_list.extend(list(part["acoustic"]))
                labels.extend(part["labels"].tolist())
                sample_ids.extend([str(x) for x in part["sample_ids"]])
                dialogue_ids.extend(part["dialogue_ids"].tolist())
        print(f"  [Cache {cache_path.stem}] Resuming from processed={start_idx}/{len(records)} (kept={len(labels)}, skipped={skipped})", flush=True)

    extractor, backbone = load_ssl_backbone(backbone_id, device=device, local_files_only=local_files_only)

    def _save_partial(proc_idx: int) -> None:
        tmp_part = cache_path.with_suffix(".partial.tmp.npz")
        np.savez(
            tmp_part,
            ssl=np.vstack(ssl_list) if ssl_list else np.zeros((0, 1), dtype=np.float16),
            acoustic=np.vstack(ac_list) if ac_list else np.zeros((0, ACOUSTIC_FEATURE_DIM), dtype=np.float32),
            labels=np.asarray(labels, dtype=np.int64),
            sample_ids=np.asarray(sample_ids),
            dialogue_ids=np.asarray(dialogue_ids, dtype=np.int64),
            skipped=np.asarray([skipped], dtype=np.int64),
            processed_count=np.asarray([proc_idx], dtype=np.int64),
        )
        tmp_part.replace(partial_path)

    for idx, rec in enumerate(records, 1):
        if idx <= start_idx:
            continue
        wav, meta = load_audio(
            rec["path"],
            target_sr=16000,
            mono=True,
            min_duration=0.05,
            max_duration=1000.0,
            silence_threshold_db=-60.0,
        )
        if not meta.is_valid:
            skipped += 1
        else:
            emb = extract_ssl_embedding_from_waveform(
                wav, extractor, backbone, device=device, max_seconds=max_seconds, pooling=pooling
            )
            ssl_list.append(emb.astype(np.float16))
            sid_str = str(rec["sample_id"])
            if extract_acoustics:
                if sid_str in ac_lookup:
                    ac_list.append(ac_lookup[sid_str].astype(np.float32))
                else:
                    proc, _ = preprocess_speech_waveform(wav, sample_rate=16000, max_seconds=max_seconds, trim_silence=True)
                    ac_vec = extract_acoustic_vector(proc, sample_rate=16000, prefer_silero_vad=False)
                    ac_list.append(ac_vec.astype(np.float32))
            labels.append(int(rec["label"]))
            sample_ids.append(sid_str)
            dialogue_ids.append(int(rec.get("dialogue_id", -1)))
        if idx % 500 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if idx % 1000 == 0:
            _save_partial(idx)
            print(f"  [Cache {cache_path.stem}] processed {idx}/{len(records)} (kept={len(labels)}, skipped={skipped})", flush=True)

    del backbone, extractor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    payload = {
        "ssl": np.vstack(ssl_list) if ssl_list else np.zeros((0, 1536), dtype=np.float16),
        "acoustic": np.vstack(ac_list) if ac_list else np.zeros((len(labels), ACOUSTIC_FEATURE_DIM), dtype=np.float32),
        "labels": np.asarray(labels, dtype=np.int64),
        "sample_ids": np.asarray(sample_ids),
        "dialogue_ids": np.asarray(dialogue_ids, dtype=np.int64),
        "skipped": np.asarray([skipped], dtype=np.int64),
    }
    np.savez_compressed(cache_path, **payload)
    if partial_path.is_file():
        try:
            partial_path.unlink()
        except OSError:
            pass
    return payload


def _standardize_pair(
    train_x: np.ndarray,
    *others: np.ndarray,
) -> Tuple[np.ndarray, Tuple[np.ndarray, ...], np.ndarray, np.ndarray]:
    x_tr = train_x.astype(np.float32)
    mean = np.mean(x_tr, axis=0, keepdims=True)
    std = np.std(x_tr, axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    tr_norm = np.nan_to_num((x_tr - mean) / std, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    out_others = tuple(
        np.nan_to_num((o.astype(np.float32) - mean) / std, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        for o in others
    )
    return tr_norm, out_others, mean.squeeze(0).astype(np.float32), std.squeeze(0).astype(np.float32)


def train_cached_head(
    train_data: Dict[str, np.ndarray],
    val_data: Dict[str, np.ndarray],
    config: SSLModelConfig,
    output_dir: Path,
    resume_checkpoint: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train a cached-feature SER head with early stopping, validation selection, and calibration."""
    seed_everything(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ssl_tr, (ssl_va,), ssl_mean, ssl_std = _standardize_pair(train_data["ssl"], val_data["ssl"])
    ac_tr, (ac_va,), ac_mean, ac_std = _standardize_pair(train_data["acoustic"], val_data["acoustic"])
    y_tr = train_data["labels"].astype(np.int64)
    y_va = val_data["labels"].astype(np.int64)

    model = SpeechHeadClassifier(
        ssl_dim=ssl_tr.shape[1],
        acoustic_dim=ac_tr.shape[1],
        architecture=config.architecture,
        hidden_dim=config.hidden_dim,
        dropout=config.dropout,
        num_classes=NUM_MELD_CLASSES,
    ).to(device)

    start_epoch = 1
    best_score = -1.0
    if resume_checkpoint is not None and Path(resume_checkpoint).is_file():
        ckpt = torch.load(resume_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_score = float(ckpt.get("best_score", -1.0))

    counts = np.bincount(y_tr, minlength=NUM_MELD_CLASSES).astype(np.float64)
    priors = counts / max(1.0, counts.sum())
    inv_weights = counts.sum() / (NUM_MELD_CLASSES * np.maximum(counts, 1.0))
    inv_weights = inv_weights / np.mean(inv_weights)

    if config.loss_type == "logit_adjusted":
        criterion: nn.Module = LogitAdjustedLoss(priors, tau=config.tau, label_smoothing=config.label_smoothing).to(device)
    elif config.loss_type == "weighted_ce":
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(inv_weights, dtype=torch.float32, device=device),
            label_smoothing=config.label_smoothing,
        )
    elif config.loss_type == "focal":
        criterion = FocalCELoss(alpha=torch.tensor(inv_weights, dtype=torch.float32), gamma=config.focal_gamma).to(device)
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)

    ds_tr = TensorDataset(torch.from_numpy(ssl_tr), torch.from_numpy(ac_tr), torch.from_numpy(y_tr))
    if config.balanced_sampling:
        sample_weights = torch.tensor(inv_weights[y_tr], dtype=torch.double)
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(y_tr), replacement=True)
        train_loader = DataLoader(ds_tr, batch_size=config.batch_size, sampler=sampler)
    else:
        train_loader = DataLoader(ds_tr, batch_size=config.batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, config.epochs), eta_min=config.learning_rate * 0.05)

    best_path = output_dir / "best_head.pt"
    last_path = output_dir / "last_head.pt"
    stale = 0
    best_epoch = 0
    best_val_logits = None
    history: List[Dict[str, Any]] = []
    started = time.perf_counter()

    ssl_va_t = torch.from_numpy(ssl_va).to(device)
    ac_va_t = torch.from_numpy(ac_va).to(device)

    for epoch in range(start_epoch, config.epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for bx_s, bx_a, by in train_loader:
            bx_s, bx_a, by = bx_s.to(device), bx_a.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(ssl_x=bx_s, acoustic_x=bx_a)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * by.size(0)
            seen += by.size(0)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(ssl_x=ssl_va_t, acoustic_x=ac_va_t).detach().cpu().numpy().astype(np.float64)
        val_probs = softmax_probs(val_logits)
        y_true_names = [MELD_CLASS_NAMES[i] for i in y_va]
        y_pred_names = [MELD_CLASS_NAMES[int(i)] for i in np.argmax(val_probs, axis=1)]
        val_res = compute_metrics(y_true_names, y_pred_names, model_name=config.architecture, split_name="val", y_probs=val_probs)
        active = int(len(set(y_pred_names)))
        # Selection score balances Macro-F1 and Weighted-F1 while penalizing class collapse
        score = (0.70 * val_res.macro_f1 + 0.30 * val_res.weighted_f1) * (1.0 if active >= 5 else 0.6)
        history.append({
            "epoch": epoch,
            "train_loss": round(total_loss / max(1, seen), 5),
            "val_acc": round(val_res.accuracy, 4),
            "val_macro_f1": round(val_res.macro_f1, 4),
            "val_weighted_f1": round(val_res.weighted_f1, 4),
            "active_classes": active,
        })

        torch.save({"epoch": epoch, "best_score": best_score, "model_state": model.state_dict()}, last_path)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_val_logits = val_logits
            stale = 0
            torch.save({
                "epoch": epoch,
                "best_score": best_score,
                "model_state": model.state_dict(),
                "config": dataclasses.asdict(config),
                "ssl_dim": int(ssl_tr.shape[1]),
                "acoustic_dim": int(ac_tr.shape[1]),
                "ssl_mean": ssl_mean,
                "ssl_std": ssl_std,
                "acoustic_mean": ac_mean,
                "acoustic_std": ac_std,
                "classes": list(MELD_CLASS_NAMES),
            }, best_path)
        else:
            stale += 1
            if stale >= config.patience:
                break

    if best_val_logits is None:
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        with torch.no_grad():
            best_val_logits = model(ssl_x=ssl_va_t, acoustic_x=ac_va_t).detach().cpu().numpy().astype(np.float64)

    # Fit post-hoc calibration on validation split (e.g. dev_cal)
    groups = val_data.get("dialogue_ids")
    cal, cal_info = fit_logit_calibration(best_val_logits, y_va, groups=groups)
    save_calibration_json(output_dir / "calibration.json", cal_info)

    raw_probs = softmax_probs(best_val_logits)
    cal_probs = softmax_probs(apply_logit_calibration(best_val_logits, cal))
    y_true_names = [MELD_CLASS_NAMES[i] for i in y_va]
    raw_res = compute_metrics(
        y_true_names,
        [MELD_CLASS_NAMES[int(i)] for i in np.argmax(raw_probs, axis=1)],
        model_name=f"{config.backbone_id}:{config.architecture}:uncal",
        split_name="val",
        training_duration_sec=time.perf_counter() - started,
        y_probs=raw_probs,
    )
    cal_res = compute_metrics(
        y_true_names,
        [MELD_CLASS_NAMES[int(i)] for i in np.argmax(cal_probs, axis=1)],
        model_name=f"{config.backbone_id}:{config.architecture}:cal",
        split_name="val",
        training_duration_sec=time.perf_counter() - started,
        y_probs=cal_probs,
    )

    meta = {
        "config": dataclasses.asdict(config),
        "best_epoch": best_epoch,
        "best_path": str(best_path),
        "val_uncalibrated": raw_res.to_dict(),
        "val_calibrated": cal_res.to_dict(),
        "calibration": cal_info,
        "history": history,
    }
    (output_dir / "training_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def evaluate_cached_head(
    checkpoint_path: Path,
    eval_data: Dict[str, np.ndarray],
    split_name: str = "dev_val",
    use_calibration: bool = True,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Evaluate a saved SpeechHeadClassifier checkpoint on a cached split."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = SpeechHeadClassifier(
        ssl_dim=int(ckpt["ssl_dim"]),
        acoustic_dim=int(ckpt["acoustic_dim"]),
        architecture=cfg["architecture"],
        hidden_dim=int(cfg["hidden_dim"]),
        dropout=float(cfg["dropout"]),
        num_classes=len(ckpt["classes"]),
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    ssl_x = (eval_data["ssl"].astype(np.float32) - ckpt["ssl_mean"]) / ckpt["ssl_std"]
    ac_x = (eval_data["acoustic"].astype(np.float32) - ckpt["acoustic_mean"]) / ckpt["acoustic_std"]
    ssl_x = np.nan_to_num(ssl_x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    ac_x = np.nan_to_num(ac_x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    started = time.perf_counter()
    with torch.no_grad():
        logits = model(ssl_x=torch.from_numpy(ssl_x), acoustic_x=torch.from_numpy(ac_x)).numpy().astype(np.float64)
    latency_ms = (time.perf_counter() - started) * 1000.0 / max(1, len(ssl_x))

    cal_path = resolve_calibration_path(Path(checkpoint_path), use_calibration=use_calibration)
    cal = load_logit_calibration(cal_path, MELD_CLASS_NAMES) if cal_path is not None else None
    probs = softmax_probs(apply_logit_calibration(logits, cal))

    y_idx = eval_data["labels"].astype(np.int64)
    y_true = [MELD_CLASS_NAMES[i] for i in y_idx]
    y_pred = [MELD_CLASS_NAMES[int(i)] for i in np.argmax(probs, axis=1)]
    res = compute_metrics(
        y_true,
        y_pred,
        model_name=f"{cfg['backbone_id']}:{cfg['architecture']}",
        split_name=split_name,
        inference_latency_ms=latency_ms,
        model_size_bytes=Path(checkpoint_path).stat().st_size,
        y_probs=probs,
    )
    return res.to_dict(), probs, logits


class SSLSpeechPredictor:
    """Inference wrapper loading frozen SSL backbone + saved SpeechHeadClassifier checkpoint."""

    def __init__(
        self,
        checkpoint_path: Path,
        device: Optional[str] = None,
        use_calibration: bool = True,
        calibration_path: Optional[Path] = None,
        local_files_only: bool = False,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Speech head checkpoint not found: {self.checkpoint_path}")

        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        self.classes = tuple(ckpt.get("classes", MELD_CLASS_NAMES))
        requested = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")
        self.device = torch.device(requested)

        self.is_partial_ft = ckpt.get("checkpoint_type") == "wavlm_partial_ft" or (
            "config" not in ckpt and "backbone" in ckpt
        )
        self.is_13layer = ckpt.get("checkpoint_type") == "wavlm_13layer_head"
        self.is_hybrid_v3 = ckpt.get("checkpoint_type") in (
            "wavlm_13l_mha_hybrid_v3",
            "wavlm_13l_mha_r2_hybrid_v3_2",
        )
        self.is_hybrid_v3_2 = ckpt.get("checkpoint_type") == "wavlm_13l_mha_r2_hybrid_v3_2"
        self.head_13l: Optional[nn.Module] = None
        self.hybrid_heads: Optional[Dict[str, Any]] = None

        if self.is_partial_ft:
            from transformers import AutoFeatureExtractor
            from speech_emotion.scripts.finetune_wavlm import WavLMAcousticClassifier

            self.backbone_id = str(ckpt.get("backbone_id") or ckpt["backbone"])
            self.architecture = "wavlm_partial_ft"
            self.pooling = "mean_std"
            self.config_dict = {
                "backbone_id": self.backbone_id,
                "architecture": self.architecture,
                "unfreeze_layers": int(ckpt.get("unfreeze_layers", 4)),
                "max_seconds": float(ckpt.get("max_seconds", 6.0)),
            }
            self.extractor = AutoFeatureExtractor.from_pretrained(self.backbone_id, local_files_only=local_files_only)
            self.full_model = WavLMAcousticClassifier(
                self.backbone_id,
                acoustic_dim=ACOUSTIC_FEATURE_DIM,
                unfreeze_top_k=int(ckpt.get("unfreeze_layers", 4)),
            )
            self.full_model.load_state_dict(ckpt["model_state"])
            self.full_model.to(self.device).eval()
            self.backbone = self.full_model.backbone
            self.head = None
            h_dim = int(self.backbone.config.hidden_size) * 2
            self.ssl_mean = np.zeros(h_dim, dtype=np.float32)
            self.ssl_std = np.ones(h_dim, dtype=np.float32)
            self.ac_mean = np.asarray(ckpt["ac_mean"], dtype=np.float32)
            self.ac_std = np.asarray(ckpt["ac_std"], dtype=np.float32)
        elif self.is_hybrid_v3:
            from speech_emotion.model.temporal_head import TemporalSERModel

            self.full_model = None
            self.head = None
            self.config_dict = dict(ckpt["config"])
            self.backbone_id = str(self.config_dict.get("backbone_id") or "microsoft/wavlm-base-plus")
            self.architecture = (
                "wavlm_13l_mha_r2_hybrid_v3_2" if self.is_hybrid_v3_2 else "wavlm_13l_mha_hybrid_v3"
            )
            self.pooling = "13layer_plus_12hz_mha_r2" if self.is_hybrid_v3_2 else "13layer_plus_12hz_mha"

            def _build_13l_from_cfg(sub_sd: Dict[str, Any], sub_cfg: Dict[str, Any]) -> nn.Module:
                arch_s = str(sub_cfg.get("arch", "weighted_linear"))
                if arch_s == "weighted_linear":
                    h = Weighted13LayerHead(
                        num_layers=13,
                        ssl_dim=1536,
                        acoustic_dim=ACOUSTIC_FEATURE_DIM,
                        dropout=float(sub_cfg.get("dropout", 0.35)),
                        fixed_layer=sub_cfg.get("fixed_layer"),
                        num_classes=len(self.classes),
                    )
                else:
                    from speech_emotion.scripts.optimize_cached_wavlm import OptimizedWeightedLayerSER
                    h = OptimizedWeightedLayerSER(
                        num_layers=13,
                        ssl_dim=1536,
                        acoustic_dim=ACOUSTIC_FEATURE_DIM,
                        arch=arch_s,
                        hidden_dim=int(sub_cfg.get("hidden_dim", 256)),
                        dropout=float(sub_cfg.get("dropout", 0.35)),
                        fixed_layer=sub_cfg.get("fixed_layer"),
                    )
                h.load_state_dict(sub_sd)
                return h.to(self.device).eval()

            h_b13 = _build_13l_from_cfg(ckpt["head_b13_state"], ckpt["head_b13_config"])
            h_a13 = _build_13l_from_cfg(ckpt["head_a13_state"], ckpt["head_a13_config"])
            mha_cfg = ckpt["head_emha_config"]
            h_emha = TemporalSERModel(
                arch=str(mha_cfg.get("arch", "mha_asp")),
                n_layers=1,
                d_model=int(mha_cfg.get("d_model", 256)),
                dropout=float(mha_cfg.get("dropout", 0.35)),
            )
            h_emha.load_state_dict(ckpt["head_emha_state"])
            h_emha = h_emha.to(self.device).eval()

            self.hybrid_heads = {
                "b13": h_b13,
                "a13": h_a13,
                "emha": h_emha,
                "weights": tuple(float(w) for w in ckpt["ensemble_weights"]),
                "layer_indices": tuple(int(k) for k in ckpt.get("layer_indices_25hz", (0, 5, 9, 11))),
                "layer_weights_12": torch.tensor(
                    ckpt.get("layer_weights_12hz", [0.08, 0.24, 0.42, 0.26]),
                    dtype=torch.float32,
                    device=self.device,
                ),
            }
            if self.is_hybrid_v3_2:
                from speech_emotion.model.temporal_head import R2SupConHead

                r2_cfg = dict(ckpt.get("r2_cfg") or {})
                h_r2 = R2SupConHead(
                    d_model=int(r2_cfg.get("d_model", 256)),
                    acoustic_dim=ACOUSTIC_FEATURE_DIM,
                    dropout=float(r2_cfg.get("dropout", 0.38)),
                    use_prototypes=bool(r2_cfg.get("use_prototypes", True)),
                )
                incompat = h_r2.load_state_dict(ckpt["r2_state"], strict=False)
                bad_missing = [k for k in incompat.missing_keys if not k.startswith(("spk_adv_head.", "aux_ac_head."))]
                if bad_missing:
                    raise RuntimeError(f"Missing R2 parameters in v3.2 checkpoint: {bad_missing}")
                h_r2 = h_r2.to(self.device).eval()
                self.hybrid_heads["r2"] = h_r2
                self.hybrid_heads["weights_v3_r2"] = tuple(float(w) for w in ckpt["weights_v3_r2"])
                self.hybrid_heads["member_temps"] = tuple(float(t) for t in ckpt["member_temps"])
                self.hybrid_heads["r2_ac_mean"] = np.asarray(ckpt["r2_ac_mean"], dtype=np.float32)
                self.hybrid_heads["r2_ac_std"] = np.asarray(ckpt["r2_ac_std"], dtype=np.float32)
            self.ssl_mean = np.zeros(1536, dtype=np.float32)
            self.ssl_std = np.ones(1536, dtype=np.float32)
            self.ac_mean = np.asarray(ckpt["ac12_mean"], dtype=np.float32)
            self.ac_std = np.asarray(ckpt["ac12_std"], dtype=np.float32)
            self.extractor, self.backbone = load_ssl_backbone(
                self.backbone_id, device=self.device, local_files_only=local_files_only
            )
        elif self.is_13layer:
            self.full_model = None
            self.head = None
            self.config_dict = dict(ckpt["config"])
            self.backbone_id = str(self.config_dict.get("backbone_id") or self.config_dict.get("backbone") or "microsoft/wavlm-base-plus")
            arch_13 = str(self.config_dict.get("arch", "weighted_linear"))
            self.architecture = f"13layer_{arch_13}"
            self.pooling = "13layer_mean_std"
            if arch_13 == "weighted_linear":
                head_13l: nn.Module = Weighted13LayerHead(
                    num_layers=13,
                    ssl_dim=1536,
                    acoustic_dim=ACOUSTIC_FEATURE_DIM,
                    dropout=float(self.config_dict.get("dropout", 0.35)),
                    fixed_layer=self.config_dict.get("fixed_layer"),
                    num_classes=len(self.classes),
                )
            elif arch_13 == "weighted_residual_adapter":
                head_13l = Weighted13LayerResidualAdapter(
                    num_layers=13,
                    ssl_dim=1536,
                    acoustic_dim=ACOUSTIC_FEATURE_DIM,
                    bottleneck_dim=int(self.config_dict.get("hidden_dim", 128)),
                    dropout=float(self.config_dict.get("dropout", 0.35)),
                    num_classes=len(self.classes),
                )
            else:
                from speech_emotion.scripts.optimize_cached_wavlm import OptimizedWeightedLayerSER
                head_13l = OptimizedWeightedLayerSER(
                    num_layers=13,
                    ssl_dim=1536,
                    acoustic_dim=ACOUSTIC_FEATURE_DIM,
                    arch=arch_13,
                    hidden_dim=int(self.config_dict.get("hidden_dim", 256)),
                    dropout=float(self.config_dict.get("dropout", 0.35)),
                    fixed_layer=self.config_dict.get("fixed_layer"),
                )
            head_13l.load_state_dict(ckpt["model_state"])
            self.head_13l = head_13l.to(self.device).eval()
            self.ssl_mean = np.zeros(1536, dtype=np.float32)
            self.ssl_std = np.ones(1536, dtype=np.float32)
            self.ac_mean = head_13l.ac_mean.detach().cpu().numpy().astype(np.float32)
            self.ac_std = head_13l.ac_std.detach().cpu().numpy().astype(np.float32)
            self.extractor, self.backbone = load_ssl_backbone(
                self.backbone_id, device=self.device, local_files_only=local_files_only
            )
        else:
            self.full_model = None
            self.config_dict = dict(ckpt["config"])
            self.backbone_id = str(self.config_dict["backbone_id"])
            self.architecture = str(self.config_dict["architecture"])
            self.pooling = str(self.config_dict.get("pooling", "mean_std"))

            self.head = SpeechHeadClassifier(
                ssl_dim=int(ckpt["ssl_dim"]),
                acoustic_dim=int(ckpt["acoustic_dim"]),
                architecture=self.architecture,
                hidden_dim=int(self.config_dict["hidden_dim"]),
                dropout=float(self.config_dict["dropout"]),
                num_classes=len(self.classes),
            ).to(self.device).eval()
            self.head.load_state_dict(ckpt["model_state"])

            self.ssl_mean = np.asarray(ckpt["ssl_mean"], dtype=np.float32)
            self.ssl_std = np.asarray(ckpt["ssl_std"], dtype=np.float32)
            self.ac_mean = np.asarray(ckpt["acoustic_mean"], dtype=np.float32)
            self.ac_std = np.asarray(ckpt["acoustic_std"], dtype=np.float32)

            self.extractor = None
            self.backbone = None
            if self.architecture != "acoustic_only":
                self.extractor, self.backbone = load_ssl_backbone(
                    self.backbone_id, device=self.device, local_files_only=local_files_only
                )

        cal_path = resolve_calibration_path(self.checkpoint_path, explicit_path=calibration_path, use_calibration=use_calibration)
        self.calibration = load_logit_calibration(cal_path, self.classes) if cal_path is not None else None
        self.model_identifier = f"{self.backbone_id.split('/')[-1]}-{self.architecture}"

    @torch.no_grad()
    def extract_13layer_stats(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16000,
        max_seconds: float = 8.0,
    ) -> Tuple[torch.Tensor, np.ndarray, Dict[str, Any]]:
        """Extract normalized (1, 13, 1536) WavLM hidden-layer mean+std tensor + 36-dim acoustics once."""
        assert self.extractor is not None and self.backbone is not None
        processed, prep_meta = preprocess_speech_waveform(
            waveform, sample_rate=sample_rate, max_seconds=max_seconds, trim_silence=True
        )
        ac_raw = extract_acoustic_vector(processed, sample_rate=sample_rate, prefer_silero_vad=False)
        arr = processed if len(processed) >= 4800 else np.pad(processed, (0, 4800 - len(processed)))
        x = torch.from_numpy(arr).to(device=self.device, dtype=torch.float32)
        if getattr(self.extractor, "do_normalize", True):
            x = (x - x.mean()) / torch.sqrt(x.var(unbiased=False) + 1e-7)
        with torch.amp.autocast("cuda", enabled=False):
            out = self.backbone(x.unsqueeze(0), output_hidden_states=True)
            hs = torch.stack([h[0].float() for h in out.hidden_states], dim=0)
            mu = hs.mean(dim=1)
            sd = hs.std(dim=1, unbiased=False) if hs.size(1) > 1 else torch.zeros_like(mu)
            vec13 = torch.cat([mu, sd], dim=-1).unsqueeze(0)
        return vec13, ac_raw, prep_meta

    @torch.inference_mode()
    def predict_waveform(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16000,
        max_seconds: float = 8.0,
        precomputed_ac: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        started = time.perf_counter()
        eff_max = float(self.config_dict.get("max_seconds", max_seconds)) if self.is_partial_ft else max_seconds
        processed, prep_meta = preprocess_speech_waveform(
            waveform, sample_rate=sample_rate, max_seconds=eff_max, trim_silence=True
        )
        if precomputed_ac is not None and not prep_meta.get("trimmed", False) and not prep_meta.get("truncated", False):
            ac_raw = np.asarray(precomputed_ac, dtype=np.float32)
        else:
            ac_raw = extract_acoustic_vector(processed, sample_rate=sample_rate, prefer_silero_vad=False)
        ac_norm = np.nan_to_num((ac_raw - self.ac_mean) / self.ac_std, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        if self.is_partial_ft:
            assert self.full_model is not None and self.extractor is not None
            arr = processed if len(processed) >= 4800 else np.pad(processed, (0, 4800 - len(processed)))
            inp = self.extractor(arr, sampling_rate=sample_rate, return_attention_mask=True, return_tensors="pt")
            ac_t = torch.from_numpy(ac_norm).unsqueeze(0).to(self.device, dtype=torch.float32)
            with torch.amp.autocast("cuda", enabled=False):
                logits_t, emb_t = self.full_model(
                    inp["input_values"].to(self.device, dtype=torch.float32),
                    inp["attention_mask"].to(self.device),
                    ac_t,
                )
            raw_logits = logits_t[0].detach().cpu().numpy().astype(np.float64)
            emb = np.nan_to_num(emb_t[0].detach().cpu().numpy().astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        elif self.is_hybrid_v3:
            assert self.hybrid_heads is not None and self.extractor is not None and self.backbone is not None
            arr = processed if len(processed) >= 4800 else np.pad(processed, (0, 4800 - len(processed)))
            x = torch.from_numpy(arr).to(device=self.device, dtype=torch.float32)
            if getattr(self.extractor, "do_normalize", True):
                x = (x - x.mean()) / torch.sqrt(x.var(unbiased=False) + 1e-7)
            with torch.amp.autocast("cuda", enabled=False):
                out = self.backbone(x.unsqueeze(0), output_hidden_states=True)
                hs = torch.stack([h[0].float() for h in out.hidden_states], dim=0)  # (13, T_50, 768)
                mu = hs.mean(dim=1)
                sd = hs.std(dim=1, unbiased=False) if hs.size(1) > 1 else torch.zeros_like(mu)
                vec13 = torch.cat([mu, sd], dim=-1).unsqueeze(0)
                ac_raw_t = torch.from_numpy(ac_raw).unsqueeze(0).to(self.device, dtype=torch.float32)
                lg_b, _, emb_b = self.hybrid_heads["b13"](vec13, ac_raw_t)
                lg_a, _, emb_a = self.hybrid_heads["a13"](vec13, ac_raw_t)

                # Extract exact 25Hz -> 12.5Hz weighted representation inside the SAME single WavLM forward pass
                sel = torch.stack([hs[k] for k in self.hybrid_heads["layer_indices"]], dim=0)  # (4, T_50, 768)
                if sel.size(1) >= 2:
                    sel_25 = F.avg_pool1d(sel.permute(0, 2, 1), kernel_size=2, stride=2).permute(2, 0, 1)  # (T_25, 4, 768)
                else:
                    sel_25 = sel.permute(1, 0, 2)
                w_seq = torch.einsum("l,tld->td", self.hybrid_heads["layer_weights_12"], sel_25)
                if w_seq.size(0) >= 2:
                    n_even = (w_seq.size(0) // 2) * 2
                    w12 = 0.5 * (w_seq[:n_even:2] + w_seq[1:n_even:2])
                else:
                    w12 = w_seq
                t12 = w12.size(0)
                frames_t = w12.unsqueeze(0).unsqueeze(2)  # (1, T_12, 1, 768)
                mask_t = torch.ones((1, t12), dtype=torch.bool, device=self.device)
                ac12_t = torch.from_numpy(ac_norm).unsqueeze(0).to(self.device, dtype=torch.float32)
                lg_e, _ = self.hybrid_heads["emha"](frames_t, mask_t, ac12_t)

                wb, wa, we = self.hybrid_heads["weights"]
                logits_t = wb * lg_b + wa * lg_a + we * lg_e
                emb_raw_t = (wb * emb_b + wa * emb_a) / max(1e-8, (wb + wa))
                if "r2" in self.hybrid_heads:
                    ac_r2 = np.nan_to_num(
                        (ac_raw - self.hybrid_heads["r2_ac_mean"]) / self.hybrid_heads["r2_ac_std"],
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    ).astype(np.float32)
                    ac_r2_t = torch.from_numpy(ac_r2).unsqueeze(0).to(self.device, dtype=torch.float32)
                    lg_r2, _ = self.hybrid_heads["r2"](vec13, w12.unsqueeze(0), mask_t, ac_r2_t)
                    w_v3, w_r2 = self.hybrid_heads["weights_v3_r2"]
                    t_v3, t_r2 = self.hybrid_heads["member_temps"]
                    logits_t = w_v3 * (logits_t / t_v3) + w_r2 * (lg_r2 / t_r2)
            raw_logits = logits_t[0].detach().cpu().numpy().astype(np.float64)
            emb = np.nan_to_num(emb_raw_t[0].detach().cpu().numpy().astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        elif self.is_13layer:
            assert self.head_13l is not None and self.extractor is not None and self.backbone is not None
            arr = processed if len(processed) >= 4800 else np.pad(processed, (0, 4800 - len(processed)))
            x = torch.from_numpy(arr).to(device=self.device, dtype=torch.float32)
            if getattr(self.extractor, "do_normalize", True):
                x = (x - x.mean()) / torch.sqrt(x.var(unbiased=False) + 1e-7)
            with torch.amp.autocast("cuda", enabled=False):
                out = self.backbone(x.unsqueeze(0), output_hidden_states=True)
                hs = torch.stack([h[0].float() for h in out.hidden_states], dim=0)
                mu = hs.mean(dim=1)
                sd = hs.std(dim=1, unbiased=False) if hs.size(1) > 1 else torch.zeros_like(mu)
                vec13 = torch.cat([mu, sd], dim=-1).unsqueeze(0)
                ac_t = torch.from_numpy(ac_raw).unsqueeze(0).to(self.device, dtype=torch.float32)
                logits_t, _, emb_raw_t = self.head_13l(vec13, ac_t)
            raw_logits = logits_t[0].detach().cpu().numpy().astype(np.float64)
            emb = np.nan_to_num(emb_raw_t[0].detach().cpu().numpy().astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        else:
            if self.architecture != "acoustic_only":
                assert self.extractor is not None and self.backbone is not None
                emb = extract_ssl_embedding_from_waveform(
                    waveform, self.extractor, self.backbone, device=self.device, sample_rate=sample_rate,
                    max_seconds=max_seconds, pooling=self.pooling,
                )
                ssl_norm = np.nan_to_num((emb - self.ssl_mean) / self.ssl_std, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            else:
                emb = np.zeros(int(self.ssl_mean.shape[0]), dtype=np.float32)
                ssl_norm = emb

            ssl_t = torch.from_numpy(ssl_norm).unsqueeze(0).to(self.device)
            ac_t = torch.from_numpy(ac_norm).unsqueeze(0).to(self.device)
            raw_logits = self.head(ssl_x=ssl_t, acoustic_x=ac_t)[0].detach().cpu().numpy().astype(np.float64)
        cal_logits = apply_logit_calibration(raw_logits, self.calibration)
        probs = softmax_probs(cal_logits)
        probs = np.clip(probs, 0.0, 1.0)
        probs /= float(np.sum(probs))
        entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
        top_idx = int(np.argmax(probs))
        return {
            "predicted_label": self.classes[top_idx],
            "confidence": float(probs[top_idx]),
            "probabilities": {cls_name: float(p) for cls_name, p in zip(self.classes, probs)},
            "raw_logits": raw_logits.tolist(),
            "embedding": emb.astype(np.float32),
            "embedding_dim": int(emb.shape[0]),
            "acoustic_vector": ac_raw.astype(np.float32),
            "prediction_entropy": entropy,
            "calibrated": self.calibration is not None,
            "calibration_method": self.calibration.method if self.calibration is not None else None,
            "model_identifier": self.model_identifier,
            "inference_latency_ms": (time.perf_counter() - started) * 1000.0,
            **prep_meta,
        }

    def predict_file(self, audio_path: Path) -> Dict[str, Any]:
        waveform, meta = load_audio(audio_path, target_sr=16000, mono=True, min_duration=0.05)
        if not meta.is_valid:
            raise ValueError(f"Invalid audio: {meta.status} ({meta.reason})")
        return self.predict_waveform(waveform, sample_rate=16000)
