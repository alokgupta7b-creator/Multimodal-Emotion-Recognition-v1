# Final official MELD test evaluation

One frozen pass over all 2,610 official test recordings in annotation order. Top-1 decisions include every recommendation, even abstain, drop and acquire. All original files are used without a reference transcript or validation substitution. The two probability streams were saved together before scoring where available. No test-dependent model choice, calibration, parameter change or repeat run.

| Output | Correct | Accuracy | Macro-F1 | Weighted-F1 | Balanced | ECE15 | Brier | NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| acoustic | 1384 | 53.03% | 29.93% | 49.78% | 29.20% | 2.26% | 0.62291 | 1.30793 |
| combined | 1437 | 55.06% | 34.68% | 52.74% | 33.15% | 2.71% | 0.59336 | 1.23958 |

Coverage was 2608/2610. Accuracy, F1 and recall metrics use the complete official denominator with unavailable outputs counted as misses. Confidence metrics use only real probability vectors. No synthetic prediction was assigned. Available-only accuracy is recorded separately in metrics.json.

The evaluator initially required a prediction for every input and stopped at test_dia38_utt4. That WAV is 304.94 seconds, above the frozen 120-second limit. The unavailable result was recorded from the exception and duration check. Evaluation resumed after that ID with completed predictions preserved. The model and configuration did not change. Timing excludes the interrupted record. No other clip was substituted.

Unavailable IDs and reasons follow.
test_dia38_utt4 — 304.94 seconds exceeds frozen 120-second maximum. Original unavailable contract returned before the evaluator stopped.
test_dia220_utt0 — duration_too_long

Acoustic is the original D_audio output. Combined is E_plus_gate after its frozen L-RBE decision. Brier is the mean sum of seven squared probability errors. NLL uses natural logs. Expected calibration error uses 15 equal-width bins of top confidence. See [metrics.json](metrics.json) for calibration bins, exact metrics and action counts.

Median and p95 file inference were 581.3 and 1598.0 ms including audio decoding. Measured device counts were {'cuda': 2610}. Repair outcomes were {'not_needed': 930, 'rejected_repair': 1329, 'accepted_repair': 349, 'unavailable': 2}. Recommendations were {'RETAIN': 2092, 'REPAIR': 324, 'ACQUIRE': 156, 'ABSTAIN': 34, 'DROP': 4}.

## Prior exposure and limitations

The official test set has previously been evaluated in this project, including WavLM v3.2 at 51.72% and a previous acoustic ensemble at 53.37%. Past training included exact waveform overlaps. The final candidate training excluded three known cross-split copies after an earlier hash comparison. The rollback encoder and L-RBE have separate histories. This is a previously exposed benchmark. Independence from pretraining, L-RBE data or shared speakers cannot be certified. No claim of an untouched holdout or 80% accuracy is made.

## Acoustic

| Emotion | Support | Predicted | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| anger | 345 | 318 | 42.77% | 39.42% | 41.03% |
| disgust | 68 | 0 | 0.00% | 0.00% | 0.00% |
| fear | 50 | 1 | 0.00% | 0.00% | 0.00% |
| joy | 402 | 284 | 43.31% | 30.60% | 35.86% |
| neutral | 1256 | 1643 | 59.95% | 78.42% | 67.95% |
| sadness | 208 | 120 | 40.83% | 23.56% | 29.88% |
| surprise | 281 | 242 | 37.60% | 32.38% | 34.80% |

Rows are true emotions. Columns are predictions.

| True | anger | disgust | fear | joy | neutral | sadness | surprise | unavailable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| anger | 136 | 0 | 0 | 24 | 148 | 7 | 30 | 0 |
| disgust | 20 | 0 | 0 | 5 | 31 | 5 | 6 | 1 |
| fear | 6 | 0 | 0 | 3 | 32 | 5 | 4 | 0 |
| joy | 25 | 0 | 0 | 123 | 215 | 11 | 27 | 1 |
| neutral | 77 | 0 | 0 | 89 | 985 | 38 | 67 | 0 |
| sadness | 21 | 0 | 1 | 11 | 109 | 49 | 17 | 0 |
| surprise | 33 | 0 | 0 | 29 | 123 | 5 | 91 | 0 |

## Combined

| Emotion | Support | Predicted | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| anger | 345 | 268 | 45.90% | 35.65% | 40.13% |
| disgust | 68 | 66 | 19.70% | 19.12% | 19.40% |
| fear | 50 | 25 | 0.00% | 0.00% | 0.00% |
| joy | 402 | 313 | 46.96% | 36.57% | 41.12% |
| neutral | 1256 | 1601 | 62.27% | 79.38% | 69.79% |
| sadness | 208 | 109 | 40.37% | 21.15% | 27.76% |
| surprise | 281 | 226 | 50.00% | 40.21% | 44.58% |

Rows are true emotions. Columns are predictions.

| True | anger | disgust | fear | joy | neutral | sadness | surprise | unavailable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| anger | 123 | 19 | 2 | 25 | 139 | 5 | 32 | 0 |
| disgust | 10 | 13 | 3 | 5 | 28 | 3 | 5 | 1 |
| fear | 7 | 5 | 0 | 3 | 26 | 6 | 3 | 0 |
| joy | 20 | 5 | 2 | 147 | 198 | 9 | 20 | 1 |
| neutral | 70 | 13 | 8 | 85 | 997 | 41 | 42 | 0 |
| sadness | 17 | 6 | 6 | 11 | 113 | 44 | 11 | 0 |
| surprise | 21 | 5 | 4 | 37 | 100 | 1 | 113 | 0 |

Frozen manifest SHA-256 is `dd94ba89e05cba829019d162902c0bc87f9f8b396ffdd9884702b1cdfeb45b3e`.
