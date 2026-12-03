"""Check 2: does NeuroKit2 give the right SDNN and RMSSD on rescaled GPU step times?

Makes 200 fake step times around 0.4 s, rescales them so the median beat is 0.8 s,
asks NeuroKit2 for SDNN and RMSSD, converts back to real seconds, and compares
with our own hand-written math. Pass = within 1%.

Runs on CPU, no GPU needed:  python checks/check2_neurokit.py
"""

import numpy as np
import neurokit2 as nk

SAMPLING_RATE = 10_000  # beats placed to 0.1 ms
TARGET_BEAT_S = 0.8     # a normal human heartbeat (75 bpm)


def hand_stats(intervals_s):
    sdnn = np.std(intervals_s, ddof=1)
    rmssd = np.sqrt(np.mean(np.diff(intervals_s) ** 2))
    return sdnn, rmssd


def neurokit_stats(step_times_s):
    scale = TARGET_BEAT_S / np.median(step_times_s)
    beat_times = np.concatenate([[0.0], np.cumsum(step_times_s * scale)])
    peaks = np.round(beat_times * SAMPLING_RATE).astype(int)
    hrv = nk.hrv_time(peaks, sampling_rate=SAMPLING_RATE, show=False)
    sdnn_s = float(hrv["HRV_SDNN"].iloc[0]) / 1000 / scale   # NeuroKit2 reports ms
    rmssd_s = float(hrv["HRV_RMSSD"].iloc[0]) / 1000 / scale
    intervals_s = np.diff(peaks) / SAMPLING_RATE / scale      # what NeuroKit2 actually saw, in real seconds
    return sdnn_s, rmssd_s, intervals_s


def run_case(name, step_times):
    nk_sdnn, nk_rmssd, seen = neurokit_stats(step_times)
    h_sdnn, h_rmssd = hand_stats(seen)
    d_sdnn = 100 * abs(nk_sdnn - h_sdnn) / h_sdnn
    d_rmssd = 100 * abs(nk_rmssd - h_rmssd) / h_rmssd
    ok = d_sdnn <= 1 and d_rmssd <= 1
    print(f"\n{name}")
    print(f"  mean step     {np.mean(step_times):.4f} s")
    print(f"  SDNN   NeuroKit2 {nk_sdnn * 1000:7.2f} ms | ours {h_sdnn * 1000:7.2f} ms | diff {d_sdnn:.2f}%")
    print(f"  RMSSD  NeuroKit2 {nk_rmssd * 1000:7.2f} ms | ours {h_rmssd * 1000:7.2f} ms | diff {d_rmssd:.2f}%")
    print(f"  {'PASS' if ok else 'FAIL'}")
    return ok, nk_rmssd


def main():
    rng = np.random.default_rng(42)
    steady = rng.normal(0.40, 0.005, 200)
    choppy = np.where(np.arange(200) % 2 == 0, 0.40, 0.58) + rng.normal(0, 0.005, 200)

    ok1, rmssd_steady = run_case("Healthy GPU (steady around 0.40 s)", steady)
    ok2, rmssd_choppy = run_case("Contention GPU (choppy 0.40 / 0.58 s)", choppy)

    print("\n===== CHECK 2 SUMMARY =====")
    print(f"NeuroKit2 matches our math within 1%: {'YES' if ok1 and ok2 else 'NO'}")
    print(f"Choppy RMSSD is {rmssd_choppy / rmssd_steady:.0f}x the steady RMSSD (should be much bigger than 1)")
    print("RESULT: " + ("use NeuroKit2" if ok1 and ok2 else "use our own math, keep NeuroKit2 as a cross-check"))


if __name__ == "__main__":
    main()
