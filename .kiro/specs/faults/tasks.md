# Tasks: Fault injector (Step 4)

- [x] 1. FaultPlan + seeded schedule + answer key
- [x] 2. Injector hooked into train.py at the start of each step
- [x] 3. Slow GPU (GPU spin, CPU sleep on CPU)
- [x] 4. Contention and overheat background programs
- [x] 5. Busy CPU with per-rank core pinning
- [x] 6. Slow network via DDP comm hook, once per step
- [x] 7. Tests: same seed same plan, plan stays in the run, labels round trip
- [x] 8. CPU check: slow 46% for 50% (pass), busy CPU shows on the sick GPU, network slows the whole job
- [x] 9. Kaggle: all 5 faults land (slow 26%, contention 139%, overheat 114%, busy CPU 7%, network 14%)
- [x] 10. Busy CPU fix: ~10 ms simulated data loading per step + 2 hogs per core
- [ ] 11. CPU % per rank (own cores) instead of whole machine
