"""Background programs that make a GPU or CPU sick. Started and stopped by the injector.

python -m flatline.faults.hog contention --gpu 1 --seed 3
python -m flatline.faults.hog overheat   --gpu 1
python -m flatline.faults.hog cpu        --cores 2,3
"""

import argparse
import os
import random
import time


def contention(gpu, seed, mem_gb=3.0):
    """Shares the GPU in uneven bursts and holds ~3 GB, like another job landing on it."""
    import torch
    dev = torch.device(f"cuda:{gpu}")
    hold = torch.empty(int(mem_gb * 2**30 // 2), dtype=torch.float16, device=dev)  # the memory clue
    a = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
    b = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
    rng = random.Random(seed)
    while True:
        busy_until = time.time() + rng.uniform(0.2, 0.8)
        while time.time() < busy_until:
            a = (a @ b) / 4096
        torch.cuda.synchronize(dev)
        time.sleep(rng.uniform(0.1, 0.4))
        hold.view(-1)[0] = 0  # keep the memory in use


def overheat(gpu):
    """Nonstop heavy math with little memory: pushes the GPU into its heat/power limit."""
    import torch
    dev = torch.device(f"cuda:{gpu}")
    a = torch.randn(2048, 2048, device=dev, dtype=torch.float16)
    b = torch.randn(2048, 2048, device=dev, dtype=torch.float16)
    while True:
        for _ in range(50):
            a = (a @ b) / 2048
        torch.cuda.synchronize(dev)


def cpu_spin(core):
    """Maxes out 1 CPU core."""
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {core})
    x = 0
    while True:
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["contention", "overheat", "cpu"])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cores", default="")
    a = ap.parse_args()
    if a.kind == "contention":
        contention(a.gpu, a.seed)
    elif a.kind == "overheat":
        overheat(a.gpu)
    else:
        import multiprocessing as mp
        cores = [int(c) for c in a.cores.split(",") if c != ""] or [0]
        # 2 spinners per core, so the training process gets only about a third of its cores
        procs = [mp.Process(target=cpu_spin, args=(c,), daemon=True) for c in cores for _ in range(2)]
        for p in procs:
            p.start()
        for p in procs:
            p.join()


if __name__ == "__main__":
    main()
