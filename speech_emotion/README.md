# Speech Emotion Recognition

The module estimates emotion probabilities for a single utterance. It can analyze the original audio alone or combine acoustic evidence with an automatic transcript.

## Specifications

- **Supported language** — English
- **Input** — Mono 16 kHz PCM WAV is preferred. Supported files are resampled. For waveform input, supply mono floating-point samples in [-1, 1] and the sample rate.
- **Duration** — At least 0.4 seconds of meaningful speech and at most 120 seconds per recording.
- **Output** — Seven MELD class probabilities, 36 acoustic features and an optional 1,536-dimensional embedding.

## Architecture and features

- **D_audio (Acoustic)** averages three calibrated predictions from Vox-Profile features extracted from the original waveform. It runs without transcription. WavLM provides the embedding.
- **E_plus_gate (Acoustic + ASR)** combines acoustic predictions with Whisper Base transcription, DistilBERT semantic features and specialist classifiers for rare emotions.
- **Rollback** uses the WavLM Base+ v3.2 hybrid checkpoint and its calibration. Select this mode explicitly.

The module detects voice activity, measures noise and clipping, and estimates prediction reliability. The separate `diarization.diarize_waveform` helper estimates speaker segments.

### Learned Repair-Benefit Estimation (L-RBE)

In combined mode, L-RBE compares the original recording with a version enhanced by Wiener filtering and dereverberation. It uses 30 paired features to assess changes in the audio representation, prediction confidence and prosody. The gate selects whether to use the enhanced recording for the combined prediction. The independent acoustic output always uses the original waveform.

## Local installation

Run from the repository root with 64-bit CPython 3.12. The Windows example uses an isolated environment outside the checkout. [Dependencies](requirements.txt) include PyTorch and torchaudio 2.6.0, Transformers, NumPy, SciPy, librosa and soundfile. The serialized L-RBE estimator requires the pinned scikit-learn 1.7.2 and joblib 1.5.2.

```powershell
py -3.12 -m venv "$HOME\speech-env"
$python = "$HOME\speech-env\Scripts\python.exe"
& $python -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r speech_emotion/requirements.txt
```

Obtain the authorized private Speech_Handover.zip separately. Verify its SHA-256 against the trusted sidecar before extraction. Extract outside the repository and preserve the folder layout. Only load trusted checkpoints and estimators because deserialization can execute code. The source distribution excludes all model assets.

```powershell
$env:SPEECH_ASSET_ROOT = "C:\Private\Speech_Handover"
$env:HF_HUB_OFFLINE = "1"
& $python -I -B "$env:SPEECH_ASSET_ROOT\verify.py"
if ($LASTEXITCODE -ne 0) { throw "Speech asset verification failed" }
```

Set the asset path before importing the module. The verification script checks all 116 hashes. The loader reports missing asset paths.

## Usage

### Command line

Use a recording obtained with consent. The last command runs the regression check with assertions enabled.

```powershell
$clip = "C:\Audio\sample.wav"
& $python -m speech_emotion.speech $clip --mode acoustic --device cpu --embedding
& $python -m speech_emotion.speech $clip --mode combined --device cpu
& $python -m speech_emotion.speech $clip --mode rollback --device cpu
& $python -m speech_emotion.check cpu $clip
```

### Python API

```python
from speech_emotion.speech import EnglishSpeech, acoustic_evidence

engine = EnglishSpeech(asr=False, device="cpu")
result = engine.predict_file("sample.wav", include_embedding=True)
vote = acoustic_evidence(result)
if vote["speech_available"]:
    scores = [vote["probabilities"][name] for name in vote["emotion_labels"]]
    embedding = vote["speech_embedding"]
```

Reuse one engine per process. The full response follows `speech_acer_contract_v1.0`. The acoustic CLI and adapter expose a smaller subset.

| Field | Meaning |
|---|---|
| emotion_labels | anger, disgust, fear, joy, neutral, sadness, surprise |
| probabilities | Normalized active distribution keyed by label |
| acoustic_probabilities | Original D_audio distribution |
| combined_probabilities, semantic_probabilities | Combined and transcript-based distributions, null in acoustic mode |
| acoustic_embedding, acoustic_features | Original 1,536 values when requested and 36 named features |
| acoustic_reliability | Audio quality times maximum acoustic probability, a heuristic |
| recommended_action | RETAIN, REPAIR, ACQUIRE, ABSTAIN or DROP |

Use acoustic mode for independent evidence alongside a text model. Count speech once. Check availability and action before consuming a result. Exclude unavailable speech and renormalize remaining inputs. A missing vote has null probabilities. The CLI exits with code 2 for unavailable speech. Combined mode suppresses transcript output unless explicitly requested with `--text`.

## Official MELD test results

Top-1 accuracy across all 2,610 test recordings, including two over the duration limit that counted as misses.

| Model | Accuracy |
|---|---:|
| D_audio (Acoustic) | 53.03% |
| E_plus_gate (Acoustic + ASR) | 55.06% |

See [EVALUATION.md](EVALUATION.md) for detailed metrics and confusion matrices.

## Limitations and licensing

Fear recognition is weak, and the models often predict neutral. Noise, accents, overlapping speech and transcription errors can affect predictions. The main inference path does not identify speakers or reliably separate overlapping voices. Prior benchmark exposure limits conclusions about generalization. Predictions estimate dataset labels and cannot establish a person's mental state.

The [feature audit](FEATURES.csv) lists 39 verified features, 21 partial, 2 blocked by missing legacy artifacts and 11 outside the supported scope.

Use only authorized recordings and model assets. Weight redistribution permissions remain unverified. See [licensing and data restrictions](LICENSES.md).
