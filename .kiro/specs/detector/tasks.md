# Tasks: Detector (Step 6)

- [x] 1. Hold, stand out, all-slow-together, warmup, 1 alert per episode
- [x] 2. Alert content from the last 5 steps + cost estimate
- [x] 3. Hang watchdog + tuned threshold baselines
- [x] 4. True onset helper for fair time-to-catch
- [x] 5. Ectopic beat cleanup before HRV (cut simulated false alarms from ~3 to 8 per run to ~0.45)
- [x] 6. Property tests: healthy never alarms, ≤1 false alarm with hiccups, 2x slow caught within 20 steps on the right GPU, all slow together never alarms, same recording same alerts, rhythm flag removes only RMSSD, watchdog fires only on a hang
- [ ] 7. Kaggle: all 4 detectors on real runs
- [ ] 8. Tune to 1 false alarm per hour on real tuning runs (Step 7)
