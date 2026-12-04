"""Flatline Step 4: the fault injector. Makes 1 GPU sick on purpose, inside train.py.

train.py calls `injector.before_step(step)` at the start of every step (after the
monitor's step_start, so any delay lands inside the measured step) and `close()` at the end.
"""

import atexit
import os
import signal
import statistics
import subprocess
import sys
import time

import torch
import torch.distributed as dist

from .schedule import FaultPlan


def split_cores(local_rank, local_world):
    """Give each local rank its own CPU cores, so a busy-CPU fault hits only 1 GPU."""
    if not hasattr(os, "sched_getaffinity"):
        return []
    cores = sorted(os.sched_getaffinity(0))
    per = max(1, len(cores) // max(1, local_world))
    return cores[local_rank * per:(local_rank + 1) * per] or cores


class Injector:
    def __init__(self, plan: FaultPlan, rank, local_rank, device, my_cores=None):
        self.plan, self.rank, self.local_rank, self.device = plan, rank, local_rank, device
        self.me = plan.kind != "none" and rank == plan.rank
        self.my_cores = my_cores or []
        self.cuda = device.type == "cuda"
        self.baseline_ms = None
        self.delay_ms = 0.0
        self.cycles_per_ms = None
        self._recent = []          # this rank's recent step times, to size the delay
        self._last = None
        self._hog = None
        self.network_active = False
        self._net_slept = False
        self.state = "waiting"     # waiting -> on -> done
        atexit.register(self.close)
        if self.me and plan.kind in ("contention", "overheat") and not self.cuda:
            raise SystemExit(f"--fault {plan.kind} needs a GPU")

    # ---- per step -------------------------------------------------------
    def before_step(self, step):
        now = time.perf_counter()
        if self._last is not None:
            self._recent.append((now - self._last) * 1000)
            self._recent = self._recent[-50:]
        self._last = now
        if not self.me:
            return
        active = self.plan.active(step)
        if active and self.state == "waiting":
            self.state = "on"
            self._start()
        elif not active and self.state == "on":
            self.state = "done"
            self._stop()
        if active and self.plan.kind == "slow":
            self._sleep(self.delay_ms)
        self.network_active = active and self.plan.kind == "network"
        self._net_slept = False    # network delay happens once per step

    def _start(self):
        self.baseline_ms = statistics.median(self._recent) if self._recent else 100.0
        self.delay_ms = self.plan.severity * self.baseline_ms
        kind = self.plan.kind
        if kind == "slow" and self.cuda:
            self.cycles_per_ms = self._calibrate()
        elif kind in ("contention", "overheat"):
            self._spawn([kind, "--gpu", str(self.device.index or 0), "--seed", str(self.plan.seed or 0)])
        elif kind == "cpu":
            self._spawn(["cpu", "--cores", ",".join(map(str, self.my_cores or [0]))])
        print(f"[fault] rank {self.rank}: {kind} ON at step {self.plan.start_step}"
              + (f" (+{self.delay_ms:.1f} ms per step)" if kind in ("slow", "network") else ""), flush=True)

    def _stop(self):
        self._kill()
        self.network_active = False
        print(f"[fault] rank {self.rank}: {self.plan.kind} OFF after step {self.plan.end_step}", flush=True)

    # ---- slow GPU: the GPU itself spins for an exact extra time ---------
    def _calibrate(self):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); torch.cuda._sleep(50_000_000); e.record(); e.synchronize()
        return 50_000_000 / s.elapsed_time(e)

    def _sleep(self, ms):
        if ms <= 0:
            return
        if self.cuda:
            torch.cuda._sleep(int(ms * self.cycles_per_ms))
        else:
            time.sleep(ms / 1000)

    # ---- slow network: hold this rank's fixes back before sharing --------
    def comm_hook(self, n_buckets_hint=1):
        injector = self

        def hook(state, bucket):
            if injector.network_active and not injector._net_slept:
                injector._net_slept = True
                time.sleep(injector.delay_ms / 1000)  # hold this rank's fixes back once per step
            fut = dist.all_reduce(bucket.buffer(), async_op=True).get_future()
            world = dist.get_world_size()
            return fut.then(lambda f: f.value()[0].div_(world))

        return hook

    # ---- background programs ---------------------------------------------
    def _spawn(self, args):
        env = dict(os.environ)
        self._hog = subprocess.Popen([sys.executable, "-m", "flatline.faults.hog", *args], env=env,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                     start_new_session=True)

    def _kill(self):
        if self._hog and self._hog.poll() is None:
            try:
                os.killpg(self._hog.pid, signal.SIGTERM)
                self._hog.wait(timeout=5)
            except Exception:
                self._hog.kill()
        self._hog = None

    def close(self):
        self._kill()
