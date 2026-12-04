"""Flatline Step 1: the training job (the "patient").

A small DDP training job that does the SAME work every step, so a healthy
GPU's step times stay flat. The model and data don't matter: fake random
data, plain linear layers.

Kaggle (2 GPUs):     !torchrun --nproc_per_node=2 examples/train.py --steps 500
Laptop (CPU only):   torchrun --nproc_per_node=4 examples/train.py --steps 50
Resume after a stop: add --resume (picks up from the last checkpoint)
Recordings:          runs/<run-id>/rank<N>.jsonl (turn off with --no-monitor)
"""

import argparse
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # find flatline/ without installing

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP


class NullMonitor:
    """Does nothing. Used with --no-monitor to measure Flatline's overhead."""

    def step_start(self): pass
    def forward_done(self): pass
    def backward_done(self): pass
    def beat(self): pass


def parse_args():
    p = argparse.ArgumentParser(description="Flatline training job")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--width", type=int, default=None, help="layer width (default: 4096 on GPU, 256 on CPU)")
    p.add_argument("--depth", type=int, default=None, help="number of layers (default: 6 on GPU, 4 on CPU)")
    p.add_argument("--batch", type=int, default=None, help="batch per GPU (default: 512 on GPU, 64 on CPU)")
    p.add_argument("--ckpt-every", type=int, default=100)
    p.add_argument("--ckpt-dir", default="runs/checkpoints")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--warmup", type=int, default=10, help="steps left out of the step-time summary")
    p.add_argument("--data-ms", type=float, default=None,
                   help="CPU work per step that stands in for real data loading (default: 10 on GPU, 0 on CPU)")
    p.add_argument("--run-id", default="dev", help="recordings go to runs/<run-id>/")
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--no-monitor", action="store_true", help="turn Flatline off (for the overhead test)")
    # Step 4: make 1 GPU sick on purpose
    p.add_argument("--fault", default="none", choices=["none", "slow", "contention", "overheat", "cpu", "network"])
    p.add_argument("--fault-rank", type=int, default=1, help="which GPU gets sick")
    p.add_argument("--fault-start", type=int, default=200, help="first sick step")
    p.add_argument("--fault-steps", type=int, default=200, help="how many steps it lasts")
    p.add_argument("--severity", type=float, default=0.3, help="slow/network: extra time as a share of a step")
    p.add_argument("--fault-seed", type=int, default=None, help="pick a random fault plan from this seed (overrides the above)")
    p.add_argument("--pin-cpus", action="store_true", help="give each GPU its own CPU cores (on by default for --fault cpu)")
    return p.parse_args()


def build_model(width, depth):
    layers = []
    for _ in range(depth - 1):
        layers += [nn.Linear(width, width), nn.ReLU()]
    layers.append(nn.Linear(width, width))
    return nn.Sequential(*layers)


def save_checkpoint(path, model, opt, step):
    tmp = path + ".tmp"
    torch.save({"step": step, "model": model.module.state_dict(), "opt": opt.state_dict()}, tmp)
    os.replace(tmp, path)  # atomic: a crash mid-save never leaves a broken checkpoint


def main():
    args = parse_args()

    use_gpu = torch.cuda.is_available()
    dist.init_process_group(backend="nccl" if use_gpu else "gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    if use_gpu:
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    width = args.width or (4096 if use_gpu else 256)
    depth = args.depth or (6 if use_gpu else 4)
    batch = args.batch or (512 if use_gpu else 64)

    # Same starting weights on every rank. Different fake data per rank, like real DDP.
    torch.manual_seed(args.seed)
    model = build_model(width, depth).to(device)
    model = DDP(model, device_ids=[local_rank] if use_gpu else None)

    # ---- Step 4: fault plan + answer key -------------------------------
    from flatline.faults import FaultPlan, Injector, make_schedule, split_cores, write_labels
    if args.fault_seed is not None:
        kinds = ("slow", "contention", "overheat", "cpu", "network") if use_gpu else ("slow", "cpu", "network")
        plan = make_schedule(args.fault_seed, world, args.steps, kinds=kinds)
    else:
        plan = FaultPlan(args.fault, args.fault_rank, args.fault_start, args.fault_steps,
                         args.severity if args.fault in ("slow", "network") else 0.0)
    if plan.kind != "none" and plan.rank >= world:
        raise SystemExit(f"--fault-rank {plan.rank} doesn't exist with {world} GPUs")
    my_cores = []
    if args.pin_cpus or plan.kind == "cpu":
        my_cores = split_cores(local_rank, int(os.environ.get("LOCAL_WORLD_SIZE", world)))
        if my_cores:
            os.sched_setaffinity(0, set(my_cores))
    injector = Injector(plan, rank, local_rank, device, my_cores)
    if plan.kind == "network":
        n_buckets = max(1, sum(p.numel() * p.element_size() for p in model.parameters()) // (25 * 2**20))
        model.register_comm_hook(state=None, hook=injector.comm_hook(n_buckets))
    if rank == 0 and not args.no_monitor:
        write_labels(os.path.join(args.out_dir, args.run_id, "labels.json"), plan, args.run_id, world, args.steps)
    if rank == 0 and plan.kind != "none":
        print(f"Fault plan: {plan.kind} on GPU {plan.rank}, steps {plan.start_step} to {plan.end_step}"
              + (f", severity {plan.severity:.0%}" if plan.severity else ""), flush=True)
    opt = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)
    loss_fn = nn.MSELoss()

    # Simulated data loading: real training prepares every batch on the CPU, which is
    # why a busy CPU slows real jobs down. Sized once so it takes about --data-ms here.
    data_ms = args.data_ms if args.data_ms is not None else (10.0 if use_gpu else 0.0)
    data_work = None
    if data_ms > 0:
        import numpy as np

        def time_sort(arr, tries=5):
            np.sort(arr)  # warm-up: the first run is always slower
            best = float("inf")
            for _ in range(tries):
                t = time.perf_counter(); np.sort(arr); best = min(best, time.perf_counter() - t)
            return best * 1000

        n = 200_000
        for _ in range(3):  # resize until 1 sort takes about data_ms
            probe = np.random.default_rng(rank).random(n)
            n = max(10_000, int(n * data_ms / max(time_sort(probe), 1e-3)))
        data_work = np.random.default_rng(rank).random(n)
        measured_data_ms = time_sort(data_work)

    gen = torch.Generator(device="cpu").manual_seed(args.seed * 1000 + rank)
    x = torch.randn(batch, width, generator=gen).to(device)
    y = torch.randn(batch, width, generator=gen).to(device)

    os.makedirs(args.ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(args.ckpt_dir, "latest.pt")
    start_step = 0
    if args.resume and os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location=device)
        model.module.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start_step = state["step"]
        if rank == 0:
            print(f"Resumed from checkpoint at step {start_step}", flush=True)

    if rank == 0:
        params = sum(p.numel() for p in model.parameters()) / 1e6
        where = torch.cuda.get_device_name(device) if use_gpu else "CPU"
        print(f"Training on {world} x {where} | model {params:.1f}M params | batch {batch}/GPU | steps {start_step}->{args.steps}", flush=True)
        if data_work is not None:
            print(f"Simulated data loading: {measured_data_ms:.1f} ms of CPU work per step", flush=True)

    if args.no_monitor:
        monitor = NullMonitor()
    else:
        from flatline.monitor import Monitor
        monitor = Monitor(args.run_id, rank, local_rank, device, out_dir=args.out_dir, append=args.resume)
        monitor.step = start_step
    step_times = []

    for step in range(start_step, args.steps):
        t0 = time.perf_counter()
        monitor.step_start()
        injector.before_step(step + 1)   # Step 4: sick steps get their extra trouble here
        if data_work is not None:
            np.sort(data_work)           # "load and prepare the batch" on the CPU

        out = model(x)                 # forward: make a guess
        loss = loss_fn(out, y)
        monitor.forward_done()

        opt.zero_grad(set_to_none=True)
        loss.backward()                # backward: figure out fixes (DDP syncs here)
        monitor.backward_done()

        opt.step()                     # update: apply fixes
        if use_gpu:
            torch.cuda.synchronize(device)
        monitor.beat()                 # 1 heartbeat done
        step_times.append(time.perf_counter() - t0)

        done = step + 1
        if rank == 0 and done % args.log_every == 0:
            recent = step_times[-args.log_every:]
            print(f"step {done:>5} | loss {loss.item():.4f} | median step {statistics.median(recent) * 1000:.1f} ms", flush=True)

        if done % args.ckpt_every == 0 or done == args.steps:
            if rank == 0:
                save_checkpoint(ckpt_path, model, opt, done)
            dist.barrier()

    injector.close()
    if hasattr(monitor, "close"):
        monitor.close()

    # Per-rank summary: are step times flat?
    kept = step_times[args.warmup:] if len(step_times) > args.warmup else step_times
    med = statistics.median(kept)
    q = statistics.quantiles(kept, n=4)          # middle half of the steps
    spread = (q[2] - q[0]) / med * 100           # ignores rare outliers
    summary = torch.tensor([med, spread], device=device)
    gathered = [torch.zeros_like(summary) for _ in range(world)]
    dist.all_gather(gathered, summary)

    if rank == 0:
        print("\n===== STEP 1 SUMMARY =====")
        for r, s in enumerate(gathered):
            print(f"rank {r}: median step {s[0].item() * 1000:.1f} ms | spread (middle half) {s[1].item():.1f}%")
        worst = max(s[1].item() for s in gathered)
        print(f"Checkpoint saved to {ckpt_path}")
        if plan.kind != "none":
            print("RESULT: fault run, so the steps aren't meant to be flat. Use checks/step4_check.py")
        elif not use_gpu:
            print("RESULT: runs on CPU. CPU timing is noisy on a laptop, so judge flatness on Kaggle's GPUs")
        elif worst < 10:
            print("RESULT: step times are flat, ready for Step 2")
        else:
            print(f"RESULT: spread is {worst:.0f}%, higher than 10%. Send this to Claude")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
