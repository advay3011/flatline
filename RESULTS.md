# Results so far

**Read this first:** these are single development runs on Kaggle (2x Tesla T4), 500 steps each, fault on GPU 1 from step 150 to 349. They show that each part works on real GPUs. They are **not** the planned tuned evaluation (100+ runs, separate tuning set, matched false-alarm rate), which isn't done yet.

## Healthy baseline

| Measure | Value |
|---|---|
| Median step | 142 ms (forward 16, backward 112 incl. sync, update 14) |
| Spread (middle half of steps) | 2.2% |
| Monitor overhead | 139.3 ms without vs 141.8 ms with (1.8%), within run-to-run noise (~2%). Fair A/B test still to do |
| Collector replay | Identical to live: 1,000 steps, 302 GPU readings, 2 ranks |

Healthy T4s under this load already hit their power cap (reason `power_cap`, clock 1590 → ~600 MHz), so every Flatline signal compares a GPU to its peers.

## Fault injector: do the faults land? (`checks/step4_check.py`)

| Fault | Whole job slower by | Clue on the sick GPU |
|---|---|---|
| Slow GPU (set 30%) | 26% | Own work (forward) 15.5 → 53.1 ms; healthy GPU 15.1 ms |
| Contention | 139% | Forward 15.9 → 62.6 ms; extra GPU memory 679 → 4,029 MB |
| Overheat / power throttle | 114% | Forward 15.6 → 46.7 ms; clock 1110 vs 1522 MHz on peer; extra memory only +190 MB |
| Busy CPU | 7% | Forward 20.2 → 27.5 ms (peer 22.4); busy 97 → 91% |
| Slow network | 14% | No GPU's own work changes; sick GPU 88% busy vs 100% |

Notes: Kaggle hides the per-GPU process list, so contention is shown by GPU memory that isn't ours. The overheat fault reported `power_cap`, not thermal throttling.

## Medical layer on real runs (`checks/step5_check.py`, before detector rules)

All 5 faults scored highest on the right GPU. Sick GPU during the fault:

| Fault | Lag (own work ÷ peer) | Choppiness (RMSSD % of peer's work) | Other |
|---|---|---|---|
| Slow | 2.2x | 1.9% | wait share 18% |
| Contention | 2.6x | **56%** (healthy ~3.5%) | clock 43% lower |
| Overheat | 2.3x | 9.6% | clock 35% lower |
| Busy CPU | 1.6x | 17% | 10 points less busy |
| Network | 1.0x | 3.1% | 14 points less busy |

Every run was saved as a real WFDB heart recording with fault and alarm annotations.

## Open issues (honest)

- **False alarms:** before the detector rules, 7 to 37 alerting steps outside faults per run from 1-step spikes. The detector adds hold, stand-out and ectopic cleanup; on simulated runs that cuts false alarms a lot, but not yet to the 1-per-hour goal. Needs tuning on real tuning runs.
- **Rhythm stats vs without:** on the real untuned runs, only the slow fault was caught sooner with rhythm stats (step 150 vs 159). Not proven yet.
- **Not built:** AI diagnosis agent (Bedrock access was blocked on a new AWS account), dashboard, approve-to-restart fix, hosted demo, full evaluation.
