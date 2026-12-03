---
inclusion: always
---

# Tech stack

- Python 3.11 on the laptop (Kaggle may be 3.10; code must run on both).
- Training: PyTorch 2.x DDP. NCCL on GPUs, gloo on CPU workers. Launched with torchrun.
- Step timing: CUDA events (never Python wall-clock for GPU work).
- GPU stats: `pynvml` from the `nvidia-ml-py` package, sampled once per second in a background thread.
- CPU stats: `psutil`.
- Collector: FastAPI + uvicorn, SQLite (2 tables: `steps`, `gpu_stats`), websocket for live data, JSONL recordings in `runs/`.
- Heart recordings: `wfdb` (PhysioNet WFDB). Heart-rate variability: `neurokit2`.
- Risk score: NEWS2 structure, our own code in `flatline/medical/`.
- Agent: Strands Agents SDK on Amazon Bedrock, a small low-cost Claude model. Tools only through our MCP server (`mcp` package).
- Dashboard: React + Vite, SVG heartbeat lines, Web Audio alarm tones.
- Tests: pytest + Hypothesis (property-based tests).
- Compute: Kaggle (2x T4) for building and most runs, Modal for 4-GPU runs, CPU workers for scale.

## Rules for code

- The monitor must never block a training step and must add under 1% to step time.
- Everything must work when replayed from a recording: same recording in, same result out.
- Faults and schedules are seeded so every run can be repeated.
- `torch` is not in pyproject dependencies because Kaggle and Modal already have it.
- Keep modules small: 1 job per file, matching the folders in `flatline/`.
