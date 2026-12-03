# Design: Monitor (Step 2)

## Files
| File | Job |
|---|---|
| `flatline/monitor/timer.py` | `StepTimer`: CUDA events (GPU) or wall clock (CPU) at 4 marks: start, fwd, bwd, end |
| `flatline/monitor/nvml.py` | `GpuSampler`: background thread, 1 reading per second |
| `flatline/monitor/sender.py` | `Sender`: background thread, writes JSONL every second, optional POST to collector |
| `flatline/monitor/monitor.py` | `Monitor`: the 4 hooks train.py calls, ties the pieces together |
| `checks/step2_summary.py` | Prints what a run recorded, per rank |

## Records
```
{"type":"step","run":"step2","rank":0,"gpu":0,"step":312,"t":...,"total_ms":142.1,"fwd_ms":38.0,"bwd_ms":95.2,"opt_ms":8.4}
{"type":"gpu","run":"step2","rank":0,"gpu":0,"t":...,"temp_c":61,"sm_clock_mhz":1590,"max_sm_clock_mhz":1590,
 "power_w":68.2,"power_limit_w":70.0,"util_pct":97,"mem_used_mb":2900,"our_mem_mb":2400,
 "reasons":["power_cap"],"processes":0,"cpu_pct":31.0}
```

## Choices
| Choice | Why |
|---|---|
| Each rank samples only its own GPU | No double counting, no locking between ranks |
| NVML handle found by GPU UUID | Still right after the fix restarts with `CUDA_VISIBLE_DEVICES` changed |
| 1 file per rank | No locking, and the collector can merge later |
| Extra memory = NVML used minus PyTorch reserved | Contention proof that works on Kaggle. Healthy GPUs show a small steady amount (CUDA's own overhead), so the detector compares against that baseline |
| Forward time is the main "own work" signal | Backward overlaps with DDP's sync, so it includes waiting |
