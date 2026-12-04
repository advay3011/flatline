# Tasks: Medical layer (Step 5)

- [x] 1. NeuroKit2 HRV with rescale + our own math cross-check (2 ms per window)
- [x] 2. 5 signals GPU vs GPU, evidence for the agent
- [x] 3. Band table + NEWS2 rules + rhythm flag
- [x] 4. WFDB record + annotations, round trip
- [x] 5. Property tests: NeuroKit2 = our RMSSD within 1%, NEWS2 never drops when worse, scaling doesn't change the worst GPU
- [x] 6. Simulated check: all 5 faults caught on the right GPU, 0 false alarms (simulated only, not results)
- [x] 7. Monitor records each GPU's own CPU cores (own_cpu_pct)
- [ ] 8. Kaggle: real runs for all 5 faults + healthy through step5_check
- [ ] 9. First look at full vs without rhythm on real runs
