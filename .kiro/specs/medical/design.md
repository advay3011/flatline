# Design: Medical layer (Step 5)

## Files
| File | Job |
|---|---|
| `flatline/medical/hrv.py` | NeuroKit2 HRV on rescaled beats; our own math as cross-check |
| `flatline/medical/signals.py` | 5 signals per GPU from a 20-step window, GPU vs GPU, plus evidence for the AI doctor |
| `flatline/medical/bands.py` | Band table (edges for scores 1, 2, 3) |
| `flatline/medical/news2.py` | Scores, total, level, single-3 rule |
| `flatline/medical/analyze.py` | Runs over a whole recording, every step, every GPU |
| `flatline/medical/wfdb_io.py` | WFDB record + annotations, write and read back |
| `flatline/sim.py` | Fake runs shaped like real Kaggle runs, for tests only |
| `checks/step5_check.py` | Signals per phase, first alert full vs without rhythm, WFDB written |

## Signals
| Signal | Formula | Why |
|---|---|---|
| lag | own forward ÷ peers' forward | Own work is the clean "which GPU" signal |
| rmssd_pct | NeuroKit2 RMSSD ÷ peers' forward × 100 | Choppiness, the rhythm stat |
| clock_drop | 1 − clock ÷ peers' clock | Overheat/power throttle and contention |
| busy_drop | peers' busy % − own busy % | The only per-GPU clue in the network fault (88 vs 100) |
| wait_share | (peers' backward − own backward) ÷ step | Peers wait for a slow GPU inside their backward |

Temperature moved out of the score (only ~4°C apart in the overheat run) and into evidence.

## Starting bands (from the Step 4 Kaggle dev runs; Step 7 re-tunes on the tuning set only)
| Signal | 1 | 2 | 3 |
|---|---|---|---|
| lag | 1.08 | 1.15 | 1.30 |
| rmssd_pct | 8 | 20 | 40 |
| clock_drop | 0.12 | 0.20 | 0.30 |
| busy_drop | 4 | 7 | 10 |
| wait_share | 0.04 | 0.08 | 0.15 |

## Known risk
RMSSD jumps on a single sudden spike, so 1 random hiccup can score a 3. The detector (Step 6) requires the alert to hold for several steps.
