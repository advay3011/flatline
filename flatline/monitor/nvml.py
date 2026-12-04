"""Reads GPU vital signs once per second in a background thread (pynvml)."""

import os
import threading
import time

import psutil
import torch

try:
    import pynvml
except ImportError:  # CPU-only machines
    pynvml = None

# Slowdown reason bits from NVML (same for the old "throttle" and new "event" names)
REASON_BITS = {
    0x1: "idle", 0x2: "app_clock_setting", 0x4: "power_cap", 0x8: "hw_slowdown",
    0x10: "sync_boost", 0x20: "thermal", 0x40: "hw_thermal", 0x80: "hw_power_brake",
    0x100: "display_clock",
}


def decode_reasons(mask):
    return [name for bit, name in REASON_BITS.items() if mask & bit]


def _nvml_handle_for(device):
    """Find the NVML handle for this CUDA device, even if CUDA_VISIBLE_DEVICES reorders GPUs."""
    props = torch.cuda.get_device_properties(device)
    uuid = getattr(props, "uuid", None)
    if uuid is not None:
        try:
            return pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{uuid}")
        except pynvml.NVMLError:
            pass
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    index = device.index or 0
    if visible:
        index = int(visible.split(",")[index])
    return pynvml.nvmlDeviceGetHandleByIndex(index)


def _safe(fn, *args):
    try:
        return fn(*args)
    except Exception:
        return None


class GpuSampler:
    """Calls `emit(record)` with this GPU's stats every `interval` seconds."""

    def __init__(self, device, emit, base, interval=1.0):
        self.device, self.emit, self.base, self.interval = device, emit, base, interval
        self._stop = threading.Event()
        self._thread = None
        self.handle = None
        if device.type == "cuda" and pynvml is not None:
            try:
                pynvml.nvmlInit()
                self.handle = _nvml_handle_for(device)
            except Exception:
                self.handle = None
        psutil.cpu_percent(interval=None)  # first call primes the counter
        psutil.cpu_percent(interval=None, percpu=True)

    def start(self):
        self._thread = threading.Thread(target=self._loop, daemon=True, name="flatline-sampler")
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def sample(self):
        per_core = psutil.cpu_percent(interval=None, percpu=True)
        mine = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else range(len(per_core))
        mine = [c for c in mine if c < len(per_core)]
        rec = dict(self.base, type="gpu", t=round(time.time(), 3),
                   cpu_pct=round(sum(per_core) / len(per_core), 1),                      # whole machine
                   own_cpu_pct=round(sum(per_core[c] for c in mine) / max(1, len(mine)), 1))  # this GPU's own cores
        h = self.handle
        if h is None:
            return rec
        getter = getattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons", None) or \
            getattr(pynvml, "nvmlDeviceGetCurrentClocksThrottleReasons")
        power = _safe(pynvml.nvmlDeviceGetPowerUsage, h)
        limit = _safe(pynvml.nvmlDeviceGetEnforcedPowerLimit, h)
        util = _safe(pynvml.nvmlDeviceGetUtilizationRates, h)
        mem = _safe(pynvml.nvmlDeviceGetMemoryInfo, h)
        mask = _safe(getter, h)
        procs = _safe(pynvml.nvmlDeviceGetComputeRunningProcesses, h)
        ours = _safe(torch.cuda.memory_reserved, self.device)
        rec.update(
            temp_c=_safe(pynvml.nvmlDeviceGetTemperature, h, pynvml.NVML_TEMPERATURE_GPU),
            sm_clock_mhz=_safe(pynvml.nvmlDeviceGetClockInfo, h, pynvml.NVML_CLOCK_SM),
            max_sm_clock_mhz=_safe(pynvml.nvmlDeviceGetMaxClockInfo, h, pynvml.NVML_CLOCK_SM),
            power_w=round(power / 1000, 1) if power is not None else None,
            power_limit_w=round(limit / 1000, 1) if limit is not None else None,
            util_pct=util.gpu if util is not None else None,
            mem_used_mb=round(mem.used / 2**20) if mem is not None else None,
            our_mem_mb=round(ours / 2**20) if ours is not None else None,
            reasons=decode_reasons(mask) if mask is not None else None,
            processes=len(procs) if procs is not None else None,
        )
        return rec

    def _loop(self):
        while not self._stop.wait(self.interval):
            self.emit(self.sample())
