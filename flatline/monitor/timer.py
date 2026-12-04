"""Times each part of a training step.

On GPU it uses CUDA events: timestamps that sit in the GPU's work queue and get
stamped when the GPU actually reaches them, so they measure real GPU time.
On CPU it uses a normal clock.
"""

import time

import torch


class StepTimer:
    MARKS = ("start", "fwd", "bwd", "end")

    def __init__(self, device):
        self.cuda = device.type == "cuda"
        self._marks = {}
        self._wall_start = 0.0
        # Make the 4 CUDA events once and reuse them every step (train.py syncs each step, so it's safe)
        self._events = {m: torch.cuda.Event(enable_timing=True) for m in self.MARKS} if self.cuda else {}

    def mark(self, name):
        if name == "start":
            self._wall_start = time.perf_counter()
        if self.cuda:
            ev = self._events[name]
            ev.record()
            self._marks[name] = ev
        else:
            self._marks[name] = time.perf_counter()

    def read(self):
        """Milliseconds for each part of the step that just finished."""
        wall_ms = (time.perf_counter() - self._wall_start) * 1000
        m = self._marks
        if self.cuda:
            m["end"].synchronize()  # cheap: train.py already synced the GPU
            fwd = m["start"].elapsed_time(m["fwd"])
            bwd = m["fwd"].elapsed_time(m["bwd"])
            opt = m["bwd"].elapsed_time(m["end"])
        else:
            fwd = (m["fwd"] - m["start"]) * 1000
            bwd = (m["bwd"] - m["fwd"]) * 1000
            opt = (m["end"] - m["bwd"]) * 1000
        return {"total_ms": round(wall_ms, 3), "fwd_ms": round(fwd, 3),
                "bwd_ms": round(bwd, 3), "opt_ms": round(opt, 3)}
