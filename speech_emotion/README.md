# English speech emotion recognition

## Inference paths

- **D_audio** uses the original waveform and averages calibrated acoustic heads over three seeds. Vox-Profile supplies acoustic representations. Semantic supervision was used during training. Inference requires no transcript. WavLM provides the original 1,536-value embedding.
- **E_plus_gate** combines acoustic heads, English Whisper Base transcription, DistilBERT semantic evidence and rare-emotion specialists. L-RBE scores original and enhanced audio using 30 paired features. The frozen gate can select Wiener filtering and dereverberation for the combined prediction. The acoustic evidence remains tied to the original recording.
- **Rollback** uses the WavLM Base+ v3.2 hybrid checkpoint and its calibration. Select this mode explicitly.

The module includes voice activity detection, noise and clipping assessment, acoustic features, confidence calibration and reliability estimation. The separate `diarization.diarize_waveform` helper estimates speaker segments. The main prediction covers one utterance and does not identify speakers or reliably separate overlapping speech.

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
$clip = "C:\Audio\sample.wav"
& $python -m speech_emotion.speech $clip --mode acoustic --device cpu --embedding
& $python -m speech_emotion.speech $clip --mode combined --device cpu
& $python -m speech_emotion.speech $clip --mode rollback --device cpu
& $python -m speech_emotion.check cpu $clip
```

Set the asset path before import. The loader checks the frozen inventory and reports missing paths. The verification script checks all 116 hashes. Use a consented English recording for the regression check. Run with assertions enabled. Existing package exports and the legacy module entry point remain available.

## Input and output

Use mono 16 kHz PCM WAV or a mono floating-point waveform in [-1, 1] with its sample rate. Supported files are resampled. Provide at least 0.4 seconds of meaningful speech and at most 120 seconds per recording.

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

## Evaluation and limitations

| Split | Recordings | D_audio accuracy | E_plus_gate accuracy |
|---|---:|---:|---:|
| Internal MELD development subset | 527 | 55.79% | 57.31% |
| Official MELD test | 2,610 | 53.03% | 55.06% |

These are speech module results. The development subset saw repeated selection. The other 581 available development recordings supported selection and calibration. One development recording lacked audio. Training excluded one corrupt item and three known test matches. Pooling 19 duplicate pairs left 9,966 distinct training waveforms. Auxiliary supervision also used 16,165 CMU-MOSEI training examples. Prior benchmark exposure limits generalization claims.

Two test recordings exceeded the duration limit and counted as misses. Fear recognition is weak, and neutral predictions are frequent. Noise, accents, overlap and transcription errors can affect results. The labels estimate dataset annotations and cannot establish a person's mental state.

The [73-item audit](FEATURES.csv) records 39 verified, 21 partial, 2 blocked by missing legacy artifacts and 11 outside English-only scope. See the [official evaluation](EVALUATION.md) and [licensing and data restrictions](LICENSES.md). Weight redistribution permissions remain unverified.
