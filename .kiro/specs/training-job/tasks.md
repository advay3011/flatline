# Tasks: Training job (Step 1)

- [x] 1. DDP setup with NCCL on GPU, gloo on CPU, 1 process per GPU
- [x] 2. Fixed model and fake data, seeded
- [x] 3. Training loop with the 4 monitor hooks and a no-op monitor
- [x] 4. Atomic checkpoint every N steps, and `--resume`
- [x] 5. End-of-run flatness summary per rank
- [x] 6. Tested on 4 CPU workers, including resume
- [ ] 7. Run 500 steps on Kaggle's 2 T4s and confirm spread under 10%
