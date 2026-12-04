"""Fake recordings shaped like the real Kaggle T4 runs from Step 4. For tests and offline demos only:
every number in results, the README or the video must come from real GPU runs."""

import random


def make_run(kind="none", world=2, steps=500, start=150, length=200, sick=1, seed=0, run="sim",
             spikes=True, all_slow=None):
    """spikes: random 1-step hiccups and busy dips like the real Kaggle runs (the cause of false alarms).
    all_slow: (first_step, last_step) where EVERY GPU slows together, like a checkpoint save."""
    rng = random.Random(seed)
    end = start + length - 1
    recs, t = [], 1000.0
    for n in range(1, steps + 1):
        on = kind != "none" and start <= n <= end
        fwd, comp = {}, {}
        for r in range(world):
            f = rng.gauss(15.5, 0.3)
            c = rng.gauss(95.0, 1.0)
            if on and r == sick:
                if kind == "slow":
                    f += 41.0
                elif kind == "contention":
                    f += rng.choice([8, 20, 45, 90, 130]); c *= 1.8
                elif kind == "overheat":
                    f = f * 3.0 + rng.gauss(0, 1.5); c *= 1.6
                elif kind == "cpu":
                    f += 7.0 + rng.gauss(0, 2.5)
            if spikes and rng.random() < 0.03:
                f += rng.uniform(5, 30)  # 1-step hiccup on 1 GPU
            if all_slow and all_slow[0] <= n <= all_slow[1]:
                f *= 1.8; c *= 1.8
            fwd[r], comp[r] = f, c
        sync = 30.0 + (20.0 if on and kind == "network" else 0.0)
        total = max(fwd[r] + comp[r] for r in range(world)) + sync + 13.6
        for r in range(world):
            recs.append({"type": "step", "run": run, "rank": r, "gpu": r, "step": n, "t": round(t, 3),
                         "total_ms": round(total, 3), "fwd_ms": round(fwd[r], 3),
                         "bwd_ms": round(total - fwd[r] - 13.6, 3), "opt_ms": 13.6})
        prev, t = t, t + total / 1000
        if int(t) != int(prev):  # 1 GPU reading per second
            for r in range(world):
                s = on and r == sick
                clock = 1410.0 + rng.gauss(0, 30)
                busy, extra, own_cpu = 100.0, 679.0, 50.0 + rng.gauss(0, 3)
                if spikes and rng.random() < 0.08:
                    busy -= rng.uniform(3, 15)  # brief busy dips seen on real T4s
                if s and kind == "contention":
                    clock, extra = 885.0, 4029.0
                if s and kind == "overheat":
                    clock, extra = 1110.0, 869.0
                if s and kind == "cpu":
                    busy, own_cpu = 91.0, 100.0
                if s and kind == "network":
                    busy = 88.0
                recs.append({"type": "gpu", "run": run, "rank": r, "gpu": r, "t": round(t, 3),
                             "temp_c": 65.0, "sm_clock_mhz": round(clock), "max_sm_clock_mhz": 1590,
                             "power_w": 60.0, "power_limit_w": 70.0, "util_pct": busy,
                             "mem_used_mb": 1700 + extra, "our_mem_mb": 1700, "reasons": ["power_cap"],
                             "processes": 0, "cpu_pct": 52.0, "own_cpu_pct": round(own_cpu, 1)})
    return recs


def labels_for(kind="none", world=2, steps=500, start=150, length=200, sick=1, run="sim"):
    if kind == "none":
        return {"kind": "none", "run": run, "world": world, "total_steps": steps}
    return {"kind": kind, "rank": sick, "start_step": start, "steps": length, "end_step": start + length - 1,
            "severity": 0.3 if kind in ("slow", "network") else 0.0, "run": run, "world": world, "total_steps": steps}
