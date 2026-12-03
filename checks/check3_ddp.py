"""Check 3: does DDP work? Every rank prints, then they all share a number at a sync.

Kaggle (2 GPUs):   !torchrun --nproc_per_node=2 checks/check3_ddp.py
Laptop (CPU only): torchrun --nproc_per_node=4 checks/check3_ddp.py
"""

import os

import torch
import torch.distributed as dist


def main():
    use_gpu = torch.cuda.is_available()
    dist.init_process_group(backend="nccl" if use_gpu else "gloo")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    if use_gpu:
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        where = torch.cuda.get_device_name(device)
    else:
        device = torch.device("cpu")
        where = "CPU"

    print(f"rank {rank} of {world} is alive on {where}", flush=True)

    # The sync: every rank adds its rank number. Everyone should end up with 0+1+...+(world-1).
    x = torch.tensor([float(rank)], device=device)
    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    expected = world * (world - 1) / 2
    ok = abs(x.item() - expected) < 1e-6
    print(f"rank {rank}: sync result {x.item():.0f}, expected {expected:.0f} -> {'PASS' if ok else 'FAIL'}", flush=True)

    dist.barrier()
    if rank == 0:
        print("\n===== CHECK 3 SUMMARY =====")
        print(f"All {world} ranks started and synced. DDP works." if ok else "Sync gave the wrong number. Stop and fix this first.")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
