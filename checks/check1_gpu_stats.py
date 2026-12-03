"""Check 1: can we see every GPU stat Flatline needs, and does GPU 0 slow itself down when hot?

Runs nonstop heavy matrix math on GPU 0 and prints, every second, for every GPU:
temperature, SM clock, power, utilization, slowdown reasons and process count.

Kaggle:  !python checks/check1_gpu_stats.py --seconds 180
"""

import argparse
import csv
import threading
import time

import pynvml
import torch

# Slowdown reason bits from NVIDIA's NVML (same values for the old "throttle" and new "event" names)
REASON_BITS = {
    0x0000000000000001: "idle",
    0x0000000000000002: "app_clock_setting",
    0x0000000000000004: "power_cap",
    0x0000000000000008: "hw_slowdown",
    0x0000000000000010: "sync_boost",
    0x0000000000000020: "thermal",
    0x0000000000000040: "hw_thermal",
    0x0000000000000080: "hw_power_brake",
    0x0000000000000100: "display_clock",
}


def reasons_of(handle):
    getter = getattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons", None) or getattr(
        pynvml, "nvmlDeviceGetCurrentClocksThrottleReasons"
    )
    try:
        mask = getter(handle)
    except pynvml.NVMLError as e:
        return f"unavailable ({e})"
    names = [name for bit, name in REASON_BITS.items() if mask & bit]
    return "+".join(names) if names else "none"


def safe(fn, *args, default="n/a"):
    try:
        return fn(*args)
    except pynvml.NVMLError:
        return default


def sample(handle):
    procs = safe(pynvml.nvmlDeviceGetComputeRunningProcesses, handle, default=None)
    power_mw = safe(pynvml.nvmlDeviceGetPowerUsage, handle, default=None)
    limit_mw = safe(pynvml.nvmlDeviceGetEnforcedPowerLimit, handle, default=None)
    util = safe(pynvml.nvmlDeviceGetUtilizationRates, handle, default=None)
    return {
        "temp_c": safe(pynvml.nvmlDeviceGetTemperature, handle, pynvml.NVML_TEMPERATURE_GPU),
        "sm_clock_mhz": safe(pynvml.nvmlDeviceGetClockInfo, handle, pynvml.NVML_CLOCK_SM),
        "max_sm_clock_mhz": safe(pynvml.nvmlDeviceGetMaxClockInfo, handle, pynvml.NVML_CLOCK_SM),
        "power_w": round(power_mw / 1000, 1) if isinstance(power_mw, int) else "n/a",
        "power_limit_w": round(limit_mw / 1000, 1) if isinstance(limit_mw, int) else "n/a",
        "util_pct": util.gpu if util is not None else "n/a",
        "reasons": reasons_of(handle),
        "processes": len(procs) if procs is not None else "n/a",
    }


def burn(stop, device):
    a = torch.randn(8192, 8192, device=device, dtype=torch.float16)
    b = torch.randn(8192, 8192, device=device, dtype=torch.float16)
    while not stop.is_set():
        for _ in range(20):
            a = a @ b
            a = a / a.abs().max()
        torch.cuda.synchronize(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=180)
    parser.add_argument("--out", default="checks/check1_results.csv")
    args = parser.parse_args()

    pynvml.nvmlInit()
    count = pynvml.nvmlDeviceGetCount()
    handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(count)]
    names = []
    for h in handles:
        name = pynvml.nvmlDeviceGetName(h)
        names.append(name.decode() if isinstance(name, bytes) else name)
    print(f"Found {count} GPU(s): {', '.join(names)}")

    stop = threading.Event()
    worker = threading.Thread(target=burn, args=(stop, torch.device("cuda:0")), daemon=True)
    worker.start()
    print(f"Burning GPU 0 for {args.seconds} s. GPU 1 stays idle for comparison.\n")

    rows = []
    start = time.time()
    try:
        while time.time() - start < args.seconds:
            t = round(time.time() - start)
            for i, h in enumerate(handles):
                s = sample(h)
                s.update({"t_s": t, "gpu": i})
                rows.append(s)
                print(f"t={t:>3}s GPU{i}  {s['temp_c']}C  {s['sm_clock_mhz']}/{s['max_sm_clock_mhz']}MHz  "
                      f"{s['power_w']}/{s['power_limit_w']}W  util {s['util_pct']}%  "
                      f"reasons={s['reasons']}  processes={s['processes']}")
            time.sleep(1)
    finally:
        stop.set()
        worker.join(timeout=10)

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Summary for GPU 0
    g0 = [r for r in rows if r["gpu"] == 0]
    temps = [r["temp_c"] for r in g0 if isinstance(r["temp_c"], int)]
    clocks = [r["sm_clock_mhz"] for r in g0 if isinstance(r["sm_clock_mhz"], int)]
    reasons = sorted({r["reasons"] for r in g0})
    procs = sorted({str(r["processes"]) for r in g0})
    missing = sorted({k for r in g0 for k, v in r.items() if v == "n/a"})

    print("\n===== CHECK 1 SUMMARY (GPU 0) =====")
    if temps:
        print(f"Temperature: {min(temps)}C -> {max(temps)}C")
    if clocks:
        drop = 100 * (max(clocks) - min(clocks)) / max(clocks)
        print(f"SM clock: highest {max(clocks)} MHz, lowest {min(clocks)} MHz ({drop:.0f}% drop)")
    print(f"Slowdown reasons seen: {', '.join(reasons)}")
    print(f"Process counts seen: {', '.join(procs)}")
    print(f"Stats NVML would not give us: {', '.join(missing) if missing else 'none'}")

    saw_heat = any("thermal" in r or "power_cap" in r for r in reasons)
    print("\nRESULT:")
    print(" - Overheat on Kaggle: " + ("YES, GPU slowed itself down" if saw_heat else "NO clock-drop reason seen, run overheat on Modal"))
    if "0" in procs or "n/a" in procs:
        print(" - Process list: hidden or empty while our own job ran. Contention evidence will need another signal. Tell Claude.")
    else:
        print(" - Process list: works")
    print(f"\nSaved every reading to {args.out}")


if __name__ == "__main__":
    main()
