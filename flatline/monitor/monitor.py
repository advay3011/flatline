"""Flatline Step 2: the monitor. Takes each GPU's vital signs.

train.py calls 4 hooks per step: step_start, forward_done, backward_done, beat.
"""

import os
import time

from .nvml import GpuSampler
from .sender import Sender
from .timer import StepTimer


class Monitor:
    def __init__(self, run_id, rank, local_rank, device, out_dir="runs", collector_url=None, append=False):
        self.base = {"run": run_id, "rank": rank, "gpu": local_rank}
        path = os.path.join(out_dir, run_id, f"rank{rank}.jsonl")
        self.sender = Sender(path, collector_url or os.environ.get("FLATLINE_COLLECTOR"), append=append)
        self.timer = StepTimer(device)
        self.sampler = GpuSampler(device, self.sender.put, self.base)
        self.sampler.start()
        self.step = 0

    def step_start(self):
        self.timer.mark("start")

    def forward_done(self):
        self.timer.mark("fwd")

    def backward_done(self):
        self.timer.mark("bwd")

    def beat(self):
        self.timer.mark("end")
        self.step += 1
        rec = dict(self.base, type="step", step=self.step, t=round(time.time(), 3))
        rec.update(self.timer.read())
        self.sender.put(rec)

    def close(self):
        self.sampler.stop()
        self.sender.close()
