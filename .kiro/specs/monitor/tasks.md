# Tasks: Monitor (Step 2)

- [x] 1. StepTimer with CUDA events and CPU fallback
- [x] 2. GpuSampler: NVML stats + memory (ours vs total) + CPU load, nulls when missing
- [x] 3. Sender: non-blocking queue, JSONL every second, optional collector POST
- [x] 4. Monitor with the 4 hooks, wired into train.py (`--run-id`, `--no-monitor`)
- [x] 5. Unit tests: reasons decode, CPU monitor writes steps
- [x] 6. CPU run: 2 workers record steps and readings
- [x] 7. Kaggle: 500 steps with monitor, every stat present on both GPUs
- [ ] 8. Overhead under 1%: first test 1.8% but run-to-run noise ~2%. Fair A/B test (3 runs each, alternating) in Step 7
