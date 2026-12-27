# Robust Feature Fusion: results (25 December 2026)

Owner: Alok. MELD test set, 2,610 utterances, 7 emotions. Macro-F1 gives each emotion equal weight.

## Method in brief
Each model gives 7 probabilities. They are temperature-calibrated on dev data, adjusted for the class prior (text only), and
combined by log pooling. A model that agrees less with the others gets less weight. A missing model is skipped.
This is decision-level fusion: it combines model outputs, not internal features.

## Main results

| System | Accuracy | Macro-F1 |
|---|---|---|
| Text alone | 60.4% | 0.438 |
| Speech alone | 53.1% | 0.299 |
| Face alone | 40.4% | 0.135 |
| Equal-weight average | 61.6% | 0.379 |
| **Proposed fusion** | **63.1%** | **0.442** |
| App's rule-based fusion | 61.0% | 0.443 |

## Missing inputs

| Available | Fusion accuracy | Fusion macro-F1 | Average accuracy | Average macro-F1 |
|---|---|---|---|---|
| All three | 63.1% | 0.442 | 61.6% | 0.379 |
| Speech + face (no text) | 53.6% | 0.285 | 49.5% | 0.194 |
| Text + face (no speech) | 57.6% | 0.428 | 60.7% | 0.387 |
| Text + speech (no face) | 62.3% | 0.443 | 63.4% | 0.438 |

## Noisy and wrong inputs (simulated damage to 30% of one model's outputs, mean of 5 runs)

| Damage | Fusion accuracy | Fusion macro-F1 | Average accuracy | Average macro-F1 |
|---|---|---|---|---|
| Random text outputs | 54.3% | 0.377 | 57.7% | 0.326 |
| Random speech outputs | 59.8% | 0.420 | 61.1% | 0.378 |
| Random face outputs | 63.0% | 0.446 | 61.9% | 0.397 |
| Confidently wrong text | 48.4% | 0.335 | 53.4% | 0.309 |
| Confidently wrong speech | 55.3% | 0.392 | 56.9% | 0.342 |
| Confidently wrong face | 62.9% | 0.444 | 57.9% | 0.352 |

## Conflicting predictions

| Models | Utterances | Fusion accuracy | Text-alone accuracy |
|---|---|---|---|
| All three agree | 775 | 80.1% | 80.4% |
| Two agree | 1,378 | 59.7% | 57.3% |
| All three differ | 447 | 44.3% | 35.3% |

## Full metrics (test set)

Precision, recall and F1 are macro averages. NLL and ECE: lower is better. The app rules output is not a calibrated probability.

| System | Utterances | Accuracy | Precision | Recall | Macro-F1 | Weighted-F1 | NLL | ECE |
|---|---|---|---|---|---|---|---|---|
| Text | 2,610 | 60.4% | 0.450 | 0.444 | 0.438 | 0.604 | 1.158 | 0.075 |
| Speech | 2,608 | 53.1% | 0.321 | 0.292 | 0.299 | 0.498 | 1.308 | 0.015 |
| Face | 2,602 | 40.4% | 0.140 | 0.149 | 0.135 | 0.335 | 1.838 | 0.143 |
| Simple average | 2,610 | 61.6% | 0.535 | 0.348 | 0.379 | 0.573 | 1.173 | 0.129 |
| Proposed fusion | 2,610 | 63.1% | 0.463 | 0.441 | 0.442 | 0.625 | 1.063 | 0.030 |
| App rules | 2,610 | 61.0% | 0.458 | 0.447 | 0.443 | 0.608 | 1.127 | 0.033 |

## Proposed fusion, per emotion

| Emotion | Precision | Recall | F1 | Utterances |
|---|---|---|---|---|
| anger | 0.527 | 0.394 | 0.451 | 345 |
| disgust | 0.250 | 0.206 | 0.226 | 68 |
| fear | 0.214 | 0.060 | 0.094 | 50 |
| joy | 0.621 | 0.562 | 0.590 | 402 |
| neutral | 0.759 | 0.798 | 0.778 | 1,256 |
| sadness | 0.355 | 0.442 | 0.394 | 208 |
| surprise | 0.516 | 0.623 | 0.565 | 281 |

## F1 per emotion, all systems

| Emotion | Text | Speech | Face | Simple average | Proposed fusion | App rules |
|---|---|---|---|---|---|---|
| anger | 0.381 | 0.410 | 0.057 | 0.368 | 0.451 | 0.397 |
| disgust | 0.241 | 0.000 | 0.000 | 0.154 | 0.226 | 0.245 |
| fear | 0.187 | 0.000 | 0.000 | 0.037 | 0.094 | 0.189 |
| joy | 0.586 | 0.359 | 0.166 | 0.501 | 0.590 | 0.589 |
| neutral | 0.759 | 0.680 | 0.602 | 0.749 | 0.778 | 0.761 |
| sadness | 0.356 | 0.299 | 0.027 | 0.319 | 0.394 | 0.359 |
| surprise | 0.555 | 0.348 | 0.094 | 0.527 | 0.565 | 0.563 |

## Confusion matrix, proposed fusion

Rows are true emotions, columns are predictions.

| True | anger | disgust | fear | joy | neutral | sadness | surprise |
|---|---|---|---|---|---|---|---|
| anger | 136 | 19 | 1 | 34 | 75 | 25 | 55 |
| disgust | 15 | 14 | 0 | 2 | 21 | 10 | 6 |
| fear | 9 | 1 | 3 | 2 | 19 | 10 | 6 |
| joy | 29 | 4 | 1 | 226 | 90 | 18 | 34 |
| neutral | 31 | 12 | 7 | 61 | 1002 | 96 | 47 |
| sadness | 15 | 5 | 2 | 13 | 65 | 92 | 16 |
| surprise | 23 | 1 | 0 | 26 | 48 | 8 | 175 |

## Conclusions
* Fusion has the highest accuracy. Its macro-F1 is level with text alone and with the app's rules.
* It is weaker than text alone on the rare emotions: fear F1 0.094 against 0.187, disgust 0.226 against 0.241.
* It helps most when the three models disagree.
* It handles a bad face model well. It depends heavily on text: when text is damaged, the simple average has higher accuracy.
* Without speech or without face, the simple average is sometimes more accurate.

## Limitations
* Eight prior settings were compared on dev data after one test run had been seen.
* Noise was simulated on model outputs, not on real audio, video or text.
* One test split. No confidence intervals for the damage, missing-input or agreement tables.
* The face model predicts mostly neutral.

Reproduce: `prepare_team_data`, then `compare_app_fusion` and `robustness_real` with `results/config_v1.json`.
