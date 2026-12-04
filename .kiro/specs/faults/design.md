# Design: Fault injector (Step 4)

## Files
| File | Job |
|---|---|
| `flatline/faults/schedule.py` | `FaultPlan`, seeded `make_schedule`, `write_labels` / `read_labels` |
| `flatline/faults/inject.py` | `Injector`: called at the start of each step, turns faults on and off, network comm hook |
| `flatline/faults/hog.py` | Background programs: GPU contention, GPU overheat, CPU spinners |
| `checks/step4_check.py` | Before / during / after table for sick vs healthy GPUs |

## How each fault works
| Fault | Mechanism | Clue it should leave |
|---|---|---|
| Slow GPU | `torch.cuda._sleep`, calibrated to the GPU's speed when the fault starts | Sick GPU's forward time up, nothing else |
| Contention | Separate process: 3 GB held, 4096² fp16 matmuls in 0.2 to 0.8 s bursts | Extra memory up, choppy steps, clock/temp normal vs peer |
| Overheat | Separate process: 2048² fp16 matmuls nonstop, little memory | Clock down / temp up vs peer, power_cap or thermal reasons, small extra memory |
| Busy CPU | Ranks pinned to their own cores; spinners on the sick rank's cores | Sick GPU's forward up, GPU busy % down, CPU % up |
| Slow network | DDP comm hook sleeps on the sick rank before its first all-reduce each step | Whole job slower, no single GPU's forward changes |

## Known limits (say these in the write-up)
- Overheat is simulated with real extra load, so it also shares the GPU. It's told apart from contention by low extra memory plus clock/temperature vs the healthy GPU.
- Healthy T4s already hit power_cap, so overheat clues must be compared GPU vs GPU.
- The network fault slows every GPU equally from the outside. Finding the sick rank needs an extra clue (a same-work sync test in Step 8 or 9).
