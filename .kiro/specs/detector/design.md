# Design: Detector (Step 6)

## Files
| File | Job |
|---|---|
| `flatline/detect/detector.py` | `FlatlineConfig` (rhythm, hold, margin, warmup, bands) + `detect()` |
| `flatline/detect/baselines.py` | `hang_watchdog`, `threshold_detector` |
| `flatline/detect/onset.py` | `true_onset`: first of 3 steps where the sick GPU's own work is 10%+ above its normal (whole step for network) |
| `flatline/medical/hrv.py` | `correct_ectopic`: hiccup cleanup before HRV |
| `checks/step6_check.py` | All 4 detectors on the same run: caught at, steps after onset, wrong GPU, false alarms |

## Why each rule exists (from the real Step 5 Kaggle runs)
| Problem seen | Rule |
|---|---|
| 7 to 37 alerting steps outside faults from 1-step spikes | Hold 5 + ectopic cleanup |
| Healthy GPU flagged during slow, CPU and network faults | Stand out by 3 points |
| Checkpoint saves and data hiccups slow every GPU | All slow together → no alert |
| "1.3% slower" in early alerts (window mostly healthy) | Alert describes the last 5 steps |

## Simulated results (shaped like Kaggle, NOT for the results table)
| Fault | Full Flatline | Without rhythm | Threshold |
|---|---|---|---|
| Slow | 7 steps after onset | 13 | 13 |
| Contention | 7 | 14 | 13 |
| Overheat | 7 | 13 | 13 |
| Busy CPU | 16 | 16 | 14 |
| Network | 21 | 21 | missed |

False alarms: ~0.45 per 70 s healthy simulated run ≈ 20+ per hour. Goal is 1 per hour, so Step 7 tunes bands, hold and margin on real tuning runs.
