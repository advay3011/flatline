# Design: Training job (Step 1)

**File:** `examples/train.py`

## Flow
```
torchrun -> init DDP (nccl on GPU, gloo on CPU) -> build model -> fake data (once)
loop: step_start -> forward -> forward_done -> backward (DDP sync) -> backward_done
      -> SGD update -> sync GPU -> beat -> log every N -> checkpoint every N
end:  gather each rank's median step + spread -> rank 0 prints the summary
```

## Choices
| Choice | Why |
|---|---|
| Plain linear layers, fake data | The model doesn't matter, only steady work |
| GPU default: width 4096, depth 6, batch 512 | About 100M params, around 2 GB per T4, steps long enough to time |
| CPU default: width 256, depth 4, batch 64 | Fast enough for 8 to 64 CPU workers |
| SGD with momentum | Uses less memory than Adam |
| Different fake data per rank | Matches real DDP, where each GPU gets its own slice |
| Spread = middle half of steps ÷ median | Ignores rare outliers like a checkpoint save |
| Atomic checkpoint (write `.tmp`, then rename) | A crash mid-save can't corrupt `latest.pt` |
| `NullMonitor` with 4 hooks | Step 2 swaps in the real monitor without touching the loop |
