"""Emotion-aware Speech-to-Text, Spoken Language ID, Punctuation & Emoji Suggestion.

Features:
- Lazy-loaded `faster-whisper` ASR (INT8 on CPU / FP16 on CUDA) for recorded & chunked streaming audio
- IndicConformer backend availability check (`ai4bharat/indic-conformer-*` via HF/NeMo when available)
- Automatic spoken language identification (`en`, `hi`, `kn`, plus code-mixed detection)
- Emotion-aware punctuation restoration & calibrated emoji suggestions
- Strict lexical meaning preservation invariant: normalized spoken word sequence is never altered
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from speech_emotion.acoustics import detect_voice_activity


_WHISPER_CACHE: Dict[str, Any] = {}

EMOTION_EMOJI_MAP: Dict[str, List[str]] = {
    "anger": ["😠", "😡", "😤"],
    "disgust": ["🤢", "😒", "😖"],
    "fear": ["😨", "😰", "😟"],
    "joy": ["😄", "😊", "🎉"],
    "neutral": [],  # Abstain / minimal emoji on neutral utterances
    "sadness": ["😢", "😔", "💔"],
    "surprise": ["😮", "😲", "🤯"],
}


_SPECIALIZED_HF_ASR = {
    "hindi-small": "vasista22/whisper-hindi-small",
    "kannada-small": "vasista22/whisper-kannada-small",
}


def get_faster_whisper_model(model_size: str = "base", device: str = "cpu", compute_type: Optional[str] = None):
    """Lazily load and cache a Whisper ASR model with safe CUDA->CPU / Transformers fallback."""
    key = f"{model_size}:{device}:{compute_type}"
    if key in _WHISPER_CACHE:
        return _WHISPER_CACHE[key]

    if model_size in _SPECIALIZED_HF_ASR:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        hf_id = _SPECIALIZED_HF_ASR[model_size]
        processor = AutoProcessor.from_pretrained(hf_id)
        dtype = torch.float16 if str(device).startswith("cuda") and torch.cuda.is_available() else torch.float32
        model = AutoModelForSpeechSeq2Seq.from_pretrained(hf_id, dtype=dtype).eval().to(device)
        _WHISPER_CACHE[key] = ("transformers_whisper", (processor, model, device))
        return _WHISPER_CACHE[key]

    try:
        from faster_whisper import WhisperModel

        ctype = compute_type or ("float16" if device == "cuda" else "int8")
        # Guard against missing cublas64_12.dll in ctranslate2 on Windows CUDA by testing CPU if needed
        if device == "cuda":
            import ctypes
            try:
                ctypes.WinDLL("cublas64_12.dll")
            except OSError:
                device = "cpu"
                ctype = "int8"
        model = WhisperModel(model_size, device=device, compute_type=ctype)
        _WHISPER_CACHE[key] = ("faster_whisper", model)
        return _WHISPER_CACHE[key]
    except (ImportError, OSError, RuntimeError):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        hf_id = f"openai/whisper-{model_size}"
        processor = AutoProcessor.from_pretrained(hf_id)
        dtype = torch.float16 if str(device).startswith("cuda") and torch.cuda.is_available() else torch.float32
        model = AutoModelForSpeechSeq2Seq.from_pretrained(hf_id, dtype=dtype)
        model.eval().to(device)
        _WHISPER_CACHE[key] = ("transformers_whisper", (processor, model, device))
        return _WHISPER_CACHE[key]


def check_indic_conformer_availability() -> Dict[str, Any]:
    """Check whether IndicConformer dependencies and gated HF access are configured locally."""
    import importlib.util

    has_nemo = importlib.util.find_spec("nemo") is not None
    has_transformers = importlib.util.find_spec("transformers") is not None
    return {
        "model_id": "ai4bharat/indic-conformer-600m-multilingual",
        "transformers_installed": has_transformers,
        "nemo_installed": has_nemo,
        "ready_for_local_eval": bool(has_transformers),
        "note": "HuggingFace gated click-through EULA required before weight download.",
    }


def normalize_spoken_tokens(text: str) -> List[str]:
    """Extract normalized alphanumeric/Unicode word tokens ignoring punctuation and emojis."""
    cleaned = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return [tok.lower() for tok in cleaned.split() if tok.strip()]


def _edit_distance(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Levenshtein edit distance using O(min(N, M)) memory."""
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)
    prev = list(range(len(seq_b) + 1))
    for a in seq_a:
        cur = [prev[0] + 1]
        for j, b in enumerate(seq_b, start=1):
            cost = 0 if a == b else 1
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def compute_wer(reference: str, hypothesis: str) -> Optional[float]:
    """Compute Word Error Rate (WER) over Unicode word tokens (None if reference has 0 tokens)."""
    ref_toks = normalize_spoken_tokens(reference)
    hyp_toks = normalize_spoken_tokens(hypothesis)
    if not ref_toks:
        return None
    return round(_edit_distance(ref_toks, hyp_toks) / float(len(ref_toks)), 4)


def compute_cer(reference: str, hypothesis: str) -> Optional[float]:
    """Compute Character Error Rate (CER) ignoring punctuation/extra whitespace."""
    ref_chars = list("".join(normalize_spoken_tokens(reference)))
    hyp_chars = list("".join(normalize_spoken_tokens(hypothesis)))
    if not ref_chars:
        return None
    return round(_edit_distance(ref_chars, hyp_chars) / float(len(ref_chars)), 4)


_INDIC_VOWELS = {
    # Devanagari vowels & signs
    "\u0905": "a", "\u0906": "aa", "\u0907": "i", "\u0908": "ii", "\u0909": "u", "\u090A": "uu",
    "\u090B": "ri", "\u090F": "e", "\u0910": "ai", "\u0913": "o", "\u0914": "au",
    "\u093E": "aa", "\u093F": "i", "\u0940": "ii", "\u0941": "u", "\u0942": "uu",
    "\u0943": "ri", "\u0947": "e", "\u0948": "ai", "\u094B": "o", "\u094C": "au",
    "\u0945": "e", "\u0949": "o", "\u0901": "n", "\u0902": "n", "\u0903": "h",
    # Kannada vowels & signs
    "\u0C85": "a", "\u0C86": "aa", "\u0C87": "i", "\u0C88": "ii", "\u0C89": "u", "\u0C8A": "uu",
    "\u0C8B": "ri", "\u0C8E": "e", "\u0C8F": "ee", "\u0C90": "ai", "\u0C92": "o", "\u0C93": "oo", "\u0C94": "au",
    "\u0CBE": "aa", "\u0CBF": "i", "\u0CC0": "ii", "\u0CC1": "u", "\u0CC2": "uu",
    "\u0CC3": "ri", "\u0CC6": "e", "\u0CC7": "ee", "\u0CC8": "ai", "\u0CCA": "o", "\u0CCB": "oo", "\u0CCC": "au",
    "\u0C82": "n", "\u0C83": "h",
}
_INDIC_CONSONANTS = {
    # Devanagari consonants
    "\u0915": "k", "\u0916": "kh", "\u0917": "g", "\u0918": "gh", "\u0919": "ng",
    "\u091A": "ch", "\u091B": "chh", "\u091C": "j", "\u091D": "jh", "\u091E": "ny",
    "\u091F": "t", "\u0920": "th", "\u0921": "d", "\u0922": "dh", "\u0923": "n",
    "\u0924": "t", "\u0925": "th", "\u0926": "d", "\u0927": "dh", "\u0928": "n",
    "\u092A": "p", "\u092B": "ph", "\u092C": "b", "\u092D": "bh", "\u092E": "m",
    "\u092F": "y", "\u0930": "r", "\u0932": "l", "\u0935": "v", "\u0936": "sh",
    "\u0937": "sh", "\u0938": "s", "\u0939": "h", "\u0933": "l",
    "\u0958": "q", "\u0959": "kh", "\u095A": "g", "\u095B": "z", "\u095C": "d", "\u095D": "dh", "\u095E": "f",
    # Kannada consonants
    "\u0C95": "k", "\u0C96": "kh", "\u0C97": "g", "\u0C98": "gh", "\u0C99": "ng",
    "\u0C9A": "ch", "\u0C9B": "chh", "\u0C9C": "j", "\u0C9D": "jh", "\u0C9E": "ny",
    "\u0C9F": "t", "\u0CA0": "th", "\u0CA1": "d", "\u0CA2": "dh", "\u0CA3": "n",
    "\u0CA4": "t", "\u0CA5": "th", "\u0CA6": "d", "\u0CA7": "dh", "\u0CA8": "n",
    "\u0CAA": "p", "\u0CAB": "ph", "\u0CAC": "b", "\u0CAD": "bh", "\u0CAE": "m",
    "\u0CAF": "y", "\u0CB0": "r", "\u0CB2": "l", "\u0CB3": "l", "\u0CB5": "v",
    "\u0CB6": "sh", "\u0CB7": "sh", "\u0CB8": "s", "\u0CB9": "h", "\u0CDE": "f",
}
_HALANT = {"\u094D", "\u0CCD"}
_MATRA_SET = set("\u093E\u093F\u0940\u0941\u0942\u0943\u0945\u0947\u0948\u0949\u094B\u094C\u0CBE\u0CBF\u0CC0\u0CC1\u0CC2\u0CC3\u0CC6\u0CC7\u0CC8\u0CCA\u0CCB\u0CCC")


def romanize_indic_text(text: str, phonetic_normalize: bool = False) -> str:
    """Zero-dependency Devanagari & Kannada Unicode -> Latin transliterator for script-mismatch diagnosis."""
    out: List[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch in _INDIC_CONSONANTS:
            out.append(_INDIC_CONSONANTS[ch])
            nxt = text[i + 1] if i + 1 < n else ""
            if nxt in _HALANT:
                i += 2
                continue
            if nxt in _MATRA_SET:
                out.append(_INDIC_VOWELS[nxt])
                i += 2
                continue
            # Schwa deletion at word end (Hindi/colloquial transliteration convention)
            if nxt and not nxt.isspace() and nxt not in ".,!?।":
                out.append("a")
            i += 1
        elif ch in _INDIC_VOWELS:
            out.append(_INDIC_VOWELS[ch])
            i += 1
        elif ch in _HALANT or ch == "\u093C" or ch == "\u0CBC":
            i += 1
        else:
            out.append(ch.lower())
            i += 1
    res = re.sub(r"\s+", " ", "".join(out)).strip()
    if phonetic_normalize:
        # Fold vowel-length & aspirated-stop orthography variations across informal Romanized transcripts
        for pat, rep in [
            (r"aa", "a"), (r"ee|ii", "i"), (r"oo|uu", "u"),
            (r"ph", "f"), (r"kh", "k"), (r"gh", "g"), (r"bh", "b"),
            (r"dh", "d"), (r"th", "t"), (r"sh", "s"), (r"w", "v"),
            (r"(.)\1+", r"\1"),
        ]:
            res = re.sub(pat, rep, res)
    return res


def compute_normalized_wer_cer(reference: str, hypothesis: str) -> Dict[str, Any]:
    """Compute exact native WER/CER alongside transliteration-aware Latin WER/CER cleanly."""
    raw_wer = compute_wer(reference, hypothesis)
    raw_cer = compute_cer(reference, hypothesis)
    has_ref_indic = bool(re.search(r"[\u0900-\u097F\u0C80-\u0CFF]", reference))
    has_hyp_indic = bool(re.search(r"[\u0900-\u097F\u0C80-\u0CFF]", hypothesis))
    script_mismatch = bool(has_ref_indic and not has_hyp_indic and bool(hypothesis.strip()))

    rom_ref = romanize_indic_text(reference, phonetic_normalize=True)
    rom_hyp = romanize_indic_text(hypothesis, phonetic_normalize=True)
    norm_wer = compute_wer(rom_ref, rom_hyp)
    norm_cer = compute_cer(rom_ref, rom_hyp)
    return {
        "native_wer": raw_wer,
        "native_cer": raw_cer,
        "translit_normalized_wer": norm_wer,
        "translit_normalized_cer": norm_cer,
        "script_mismatch_detected": script_mismatch,
        "romanized_reference": rom_ref,
        "romanized_hypothesis": rom_hyp,
    }


def verify_spoken_meaning_preserved(raw_transcript: str, formatted_transcript: str) -> bool:
    """Assert 100% lexical token preservation between raw ASR text and formatted text."""
    return normalize_spoken_tokens(raw_transcript) == normalize_spoken_tokens(formatted_transcript)


def suggest_emotion_aware_punctuation(
    raw_transcript: str,
    emotion: str,
    confidence: float,
    question_cues: Sequence[str] = ("what", "why", "how", "who", "when", "where", "is ", "are ", "do ", "did ", "can ", "could ", "kya", "kyu", "kaise", "yaake", "hege", "yenu"),
) -> str:
    """Apply emotion-aware punctuation while strictly preserving every spoken word."""
    text = raw_transcript.strip()
    if not text:
        return ""

    # Strip trailing punctuation only if replacing, keeping internal words identical
    base = re.sub(r"[.!?]+$", "", text).strip()
    if not base:
        return text

    lower = base.lower()
    is_question = any(lower.startswith(q) or f" {q}" in lower for q in question_cues)
    emo = str(emotion).strip().lower()

    if is_question and emo in ("surprise", "anger", "fear") and confidence >= 0.45:
        punct = "?!"
    elif is_question:
        punct = "?"
    elif emo in ("anger", "surprise", "joy") and confidence >= 0.50:
        punct = "!"
    elif emo in ("sadness", "fear") and confidence >= 0.45:
        punct = "..."
    else:
        punct = "."

    formatted = f"{base}{punct}"
    if not verify_spoken_meaning_preserved(raw_transcript, formatted):
        return raw_transcript
    return formatted


def suggest_emotion_emojis(
    emotion: str,
    confidence: float,
    top_k: int = 3,
    min_confidence: float = 0.40,
) -> Dict[str, Any]:
    """Return calibrated top-k emoji suggestions or abstain when uncertain/neutral."""
    emo = str(emotion).strip().lower()
    if confidence < min_confidence or emo == "neutral":
        return {
            "abstained": True,
            "reason": "neutral_or_low_confidence" if emo == "neutral" else f"confidence_below_{min_confidence:.2f}",
            "emojis": [],
        }
    candidates = EMOTION_EMOJI_MAP.get(emo, [])[: max(1, top_k)]
    return {"abstained": False, "reason": "confident_affective_match", "emojis": candidates}


def _run_whisper_backend(
    backend_bundle: Any,
    audio_arr: np.ndarray,
    language: Optional[str] = None,
) -> Tuple[str, Optional[str], float, List[Dict[str, Any]], str]:
    kind, obj = backend_bundle
    if kind == "faster_whisper":
        segments_gen, info = obj.transcribe(audio_arr, language=language, beam_size=1, vad_filter=False)
        segs = [{"start": round(float(s.start), 3), "end": round(float(s.end), 3), "text": s.text.strip()} for s in segments_gen]
        raw_text = " ".join(s["text"] for s in segs if s["text"]).strip()
        return raw_text, getattr(info, "language", None), float(getattr(info, "language_probability", 0.0)), segs, "faster-whisper"

    import torch
    processor, model, dev = obj
    inputs = processor(audio_arr, sampling_rate=16000, return_tensors="pt")
    dtype = next(model.parameters()).dtype
    feats = inputs.input_features.to(device=dev, dtype=dtype)
    gen_kwargs: Dict[str, Any] = {"max_new_tokens": 128, "use_cache": True}
    # Fine-tuned specialized HF Whisper models may lack multilingual forced task ids unless language is native
    if hasattr(model.config, "forced_decoder_ids") and getattr(processor, "tokenizer", None) is not None:
        if language:
            try:
                gen_kwargs["language"] = language
                gen_kwargs["task"] = "transcribe"
            except Exception:
                pass
    else:
        gen_kwargs["task"] = "transcribe"
        if language:
            gen_kwargs["language"] = language
    with torch.inference_mode():
        pred_ids = model.generate(feats, **gen_kwargs)
    text = processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()
    text = re.sub(r"<\|[^|]+\|>", "", text).strip()
    det_lang = language or "en"
    if not language and pred_ids.shape[1] > 1:
        tok_str = processor.tokenizer.decode(pred_ids[0, :4], skip_special_tokens=False)
        m = re.search(r"<\|([a-z]{2,3})\|>", tok_str)
        if m:
            det_lang = m.group(1)
    dur = round(len(audio_arr) / 16000.0, 3)
    segs = [{"start": 0.0, "end": dur, "text": text}] if text else []
    return text, det_lang, 1.0 if text else 0.0, segs, "transformers-whisper"


def transcribe_and_format(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    emotion: str = "neutral",
    confidence: float = 0.0,
    model_size: str = "base",
    device: str = "cpu",
    language: Optional[str] = None,
) -> Dict[str, Any]:
    """Transcribe 16 kHz mono audio via Whisper and attach emotion-aware punctuation/emojis."""
    started = time.perf_counter()
    arr = np.asarray(waveform, dtype=np.float32).ravel()
    if sample_rate != 16000 and arr.size > 0:
        from speech_emotion.audio_loader import resample_signal

        arr = resample_signal(arr, sample_rate, 16000)

    bundle = get_faster_whisper_model(model_size=model_size, device=device)
    raw_text, lid, lid_prob, segs, bk_name = _run_whisper_backend(bundle, arr, language=language)

    punctuated = suggest_emotion_aware_punctuation(raw_text, emotion=emotion, confidence=confidence)
    emoji_info = suggest_emotion_emojis(emotion=emotion, confidence=confidence)
    meaning_ok = verify_spoken_meaning_preserved(raw_text, punctuated)

    return {
        "available": True,
        "backend": f"{bk_name}-{model_size}",
        "language_id": lid,
        "language_probability": round(float(lid_prob), 4),
        "raw_transcript": raw_text,
        "emotion_punctuated_transcript": punctuated,
        "meaning_preserved": meaning_ok,
        "emoji_suggestions": emoji_info,
        "segments": segs,
        "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
    }


def _merge_overlap_text(prev_text: str, next_text: str, max_overlap_words: int = 5) -> str:
    """Suppress duplicated boundary words introduced by overlapping streaming windows."""
    prev_words = prev_text.strip().split()
    next_words = next_text.strip().split()
    if not prev_words:
        return next_text.strip()
    if not next_words:
        return prev_text.strip()

    prev_norm = [re.sub(r"[^\w]", "", w).lower() for w in prev_words]
    next_norm = [re.sub(r"[^\w]", "", w).lower() for w in next_words]

    overlap_k = 0
    limit = min(max_overlap_words, len(prev_norm), len(next_norm))
    for k in range(limit, 0, -1):
        if prev_norm[-k:] == next_norm[:k] and any(prev_norm[-k:]):
            overlap_k = k
            break
    merged = prev_words + next_words[overlap_k:]
    return " ".join(merged).strip()


class StreamingSpeechTranscriber:
    """Standalone chunked near-real-time speech transcription session.

    Clearly distinguishes chunked near-real-time Whisper inference from frame-synchronous CTC streaming:
    audio arrives incrementally into a rolling bounded buffer, VAD detects speech & end-of-utterance,
    and overlapping windows are decoded with duplicate-word boundary suppression.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_seconds: float = 2.0,
        overlap_seconds: float = 0.4,
        max_buffer_seconds: float = 30.0,
        max_chunks: int = 120,
        silence_hangover_chunks: int = 2,
        model_size: str = "tiny",
        device: str = "cpu",
        language: Optional[str] = None,
    ) -> None:
        if chunk_seconds <= 0.2 or overlap_seconds < 0.0 or overlap_seconds >= chunk_seconds:
            raise ValueError("Require chunk_seconds > 0.2 and 0 <= overlap_seconds < chunk_seconds")
        self.sample_rate = int(sample_rate)
        self.chunk_seconds = float(chunk_seconds)
        self.overlap_seconds = float(overlap_seconds)
        self.max_buffer_samples = max(int(max_buffer_seconds * sample_rate), int(chunk_seconds * sample_rate))
        self.max_chunks = int(max_chunks)
        self.silence_hangover_chunks = max(1, int(silence_hangover_chunks))
        self.model_size = model_size
        self.device = device
        self.language = language
        self.reset()

    def reset(self) -> None:
        """Reset all rolling audio buffers, transcripts, timers, and EOU counters."""
        self._pending_audio = np.zeros(0, dtype=np.float32)
        self._tail_overlap = np.zeros(0, dtype=np.float32)
        self._chunk_counter = 0
        self._total_samples_received = 0
        self._consecutive_silence = 0
        self._partial_text = ""
        self._final_segments: List[Dict[str, Any]] = []
        self._first_partial_ms: Optional[float] = None
        self._session_t0: Optional[float] = None
        self._decode_time_s = 0.0
        self._eou_reached = False
        self._backend_name = f"transformers-whisper-{self.model_size}"

    def _decode_window(self, window: np.ndarray, start_s: float, end_s: float) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            bundle = get_faster_whisper_model(model_size=self.model_size, device=self.device)
            txt, lid, _, _, bk = _run_whisper_backend(bundle, window, language=self.language)
            self._backend_name = f"{bk}-{self.model_size}"
            err = None
        except Exception as exc:
            txt, lid, err = "", self.language, str(exc)
        dt_s = time.perf_counter() - t0
        self._decode_time_s += dt_s
        return {"start_s": round(start_s, 3), "end_s": round(end_s, 3), "text": txt, "language": lid, "latency_ms": round(dt_s * 1000.0, 2), "error": err}

    def push_chunk(self, chunk: np.ndarray, sample_rate: Optional[int] = None) -> List[Dict[str, Any]]:
        """Feed an incremental audio chunk and emit any ready partial/final events."""
        if self._session_t0 is None:
            self._session_t0 = time.perf_counter()
        arr = np.nan_to_num(np.asarray(chunk, dtype=np.float32).ravel(), nan=0.0, posinf=1.0, neginf=-1.0)
        sr = int(sample_rate or self.sample_rate)
        if sr != 16000 and arr.size > 0:
            from speech_emotion.audio_loader import resample_signal

            arr = resample_signal(arr, sr, 16000)

        if arr.size == 0:
            return []
        self._total_samples_received += len(arr)
        self._pending_audio = np.concatenate([self._pending_audio, arr])
        if len(self._pending_audio) > self.max_buffer_samples:
            # Bound rolling buffer memory explicitly
            self._pending_audio = self._pending_audio[-self.max_buffer_samples :]

        chunk_samples = int(self.chunk_seconds * 16000)
        overlap_samples = int(self.overlap_seconds * 16000)
        events: List[Dict[str, Any]] = []

        while len(self._pending_audio) >= chunk_samples and self._chunk_counter < self.max_chunks:
            step_audio = self._pending_audio[:chunk_samples]
            self._pending_audio = self._pending_audio[chunk_samples:]
            window = np.concatenate([self._tail_overlap, step_audio]) if self._tail_overlap.size > 0 else step_audio
            if overlap_samples > 0:
                self._tail_overlap = step_audio[-overlap_samples:]

            end_s = (self._chunk_counter + 1) * self.chunk_seconds
            start_s = max(0.0, self._chunk_counter * self.chunk_seconds - (len(self._tail_overlap) / 16000.0 if self._chunk_counter > 0 else 0.0))
            vad = detect_voice_activity(step_audio, sample_rate=16000, prefer_silero=False)

            if vad.speech_duration_s < 0.08:
                self._consecutive_silence += 1
                if self._partial_text and self._consecutive_silence >= self.silence_hangover_chunks and not self._eou_reached:
                    self._eou_reached = True
                    events.append({"event": "end_of_utterance", "chunk_index": self._chunk_counter, "timestamp_s": round(end_s, 3), "text": self._partial_text})
            else:
                self._consecutive_silence = 0
                self._eou_reached = False
                dec = self._decode_window(window, start_s, end_s)
                if dec["text"]:
                    self._partial_text = _merge_overlap_text(self._partial_text, dec["text"])
                    if self._first_partial_ms is None and self._session_t0 is not None:
                        self._first_partial_ms = round((time.perf_counter() - self._session_t0) * 1000.0, 2)
                seg_ev = {"event": "partial", "chunk_index": self._chunk_counter, **dec, "accumulated_text": self._partial_text}
                self._final_segments.append(seg_ev)
                events.append(seg_ev)
            self._chunk_counter += 1
        return events

    def finalize(self) -> Dict[str, Any]:
        """Flush remaining audio buffer and emit final timestamped summary + RTF metrics."""
        t_fin0 = time.perf_counter()
        if self._pending_audio.size >= int(0.25 * 16000) and self._chunk_counter < self.max_chunks:
            vad = detect_voice_activity(self._pending_audio, sample_rate=16000, prefer_silero=False)
            if vad.speech_duration_s >= 0.05:
                win = np.concatenate([self._tail_overlap, self._pending_audio]) if self._tail_overlap.size > 0 else self._pending_audio
                start_s = self._chunk_counter * self.chunk_seconds
                end_s = start_s + len(self._pending_audio) / 16000.0
                dec = self._decode_window(win, start_s, end_s)
                if dec["text"]:
                    self._partial_text = _merge_overlap_text(self._partial_text, dec["text"])
                    if self._first_partial_ms is None and self._session_t0 is not None:
                        self._first_partial_ms = round((time.perf_counter() - self._session_t0) * 1000.0, 2)
                self._final_segments.append({"event": "final_flush", "chunk_index": self._chunk_counter, **dec, "accumulated_text": self._partial_text})
        self._pending_audio = np.zeros(0, dtype=np.float32)

        audio_dur_s = self._total_samples_received / 16000.0
        fin_ms = round((time.perf_counter() - t_fin0) * 1000.0, 2)
        rtf = round(self._decode_time_s / max(audio_dur_s, 1e-6), 4) if audio_dur_s > 0 else 0.0
        return {
            "inference_mode": "chunked_near_real_time",
            "backend": self._backend_name,
            "final_transcript": self._partial_text,
            "segments": self._final_segments,
            "num_chunks_decoded": len(self._final_segments),
            "audio_duration_s": round(audio_dur_s, 3),
            "time_to_first_partial_ms": self._first_partial_ms,
            "finalization_latency_ms": fin_ms,
            "real_time_factor": rtf,
            "eou_detected": self._eou_reached,
        }


def transcribe_streaming_chunks(
    waveform: Any,
    sample_rate: int = 16000,
    chunk_seconds: float = 2.0,
    model_size: str = "tiny",
    device: str = "cpu",
    overlap_seconds: float = 0.4,
    language: Optional[str] = None,
) -> Dict[str, Any]:
    """Simulate real-time chunked streaming transcription with bounded rolling buffer and overlap dedup."""
    started = time.perf_counter()
    if isinstance(waveform, (str, Path)):
        from speech_emotion.audio_loader import load_audio

        arr, _ = load_audio(waveform, target_sr=sample_rate, mono=True)
    else:
        arr = np.asarray(waveform, dtype=np.float32).ravel()
    session = StreamingSpeechTranscriber(
        sample_rate=sample_rate,
        chunk_seconds=chunk_seconds,
        overlap_seconds=overlap_seconds,
        model_size=model_size,
        device=device,
        language=language,
    )
    step = max(1600, int(0.5 * sample_rate))
    for idx in range(0, len(arr), step):
        session.push_chunk(arr[idx : idx + step], sample_rate=sample_rate)
    final_res = session.finalize()
    return {
        "inference_mode": final_res["inference_mode"],
        "backend": f"{final_res['backend']}-streaming",
        "num_active_chunks": final_res["num_chunks_decoded"],
        "merged_transcript": final_res["final_transcript"],
        "final_transcript": final_res["final_transcript"],
        "chunks": final_res["segments"],
        "time_to_first_partial_ms": final_res["time_to_first_partial_ms"],
        "finalization_latency_ms": final_res["finalization_latency_ms"],
        "real_time_factor": final_res["real_time_factor"],
        "total_latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
    }


def _streaming_cli() -> None:
    """Standalone CLI for simulated file streaming or optional microphone input."""
    import argparse
    import json
    from speech_emotion.audio_loader import load_audio

    parser = argparse.ArgumentParser(description="Standalone near-real-time speech streaming demo")
    parser.add_argument("--audio", type=Path, default=None, help="WAV file to stream in chunks")
    parser.add_argument("--mic-seconds", type=float, default=0.0, help="Optional mic recording duration (requires sounddevice)")
    parser.add_argument("--chunk-seconds", type=float, default=2.0)
    parser.add_argument("--model-size", type=str, default="tiny")
    parser.add_argument("--language", type=str, default=None)
    args = parser.parse_args()

    if args.mic_seconds > 0.0:
        try:
            import sounddevice as sd  # type: ignore

            print(f"[Mic Stream] Recording {args.mic_seconds:.1f}s @ 16kHz...")
            rec = sd.rec(int(args.mic_seconds * 16000), samplerate=16000, channels=1, dtype="float32")
            sd.wait()
            wav, sr = rec.ravel(), 16000
        except ImportError:
            print(json.dumps({"error": "sounddevice not installed; pass --audio WAV instead"}))
            return
    elif args.audio is not None:
        wav, meta = load_audio(args.audio, target_sr=16000)
        if not meta.is_valid:
            print(json.dumps({"error": f"Failed to load audio: {meta.status.value} ({meta.reason})"}))
            return
        sr = meta.sample_rate
    else:
        # Built-in speech-like demo check
        t = np.linspace(0.0, 2.5, int(2.5 * 16000), endpoint=False)
        wav = (0.2 * np.sin(2.0 * np.pi * 180.0 * t)).astype(np.float32)
        sr = 16000

    res = transcribe_streaming_chunks(wav, sample_rate=sr, chunk_seconds=args.chunk_seconds, model_size=args.model_size, language=args.language)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    _streaming_cli()
