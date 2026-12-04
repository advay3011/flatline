"""Heart-rate variability on GPU step times, using NeuroKit2 (real heart software).

Each step = 1 heartbeat. Step times are rescaled so the median beat looks like a
human heartbeat (0.8 s), NeuroKit2 computes the stats, and we scale back to real ms.
Scaling every beat by the same number never changes which GPU looks worst.
"""

import warnings

import numpy as np

HUMAN_BEAT_MS = 800.0
SAMPLING_RATE = 10_000  # beats placed to 0.1 ms in heart time


def hand_hrv(intervals_ms):
    """Our own math, used as a cross-check and as a fallback."""
    x = np.asarray(intervals_ms, dtype=float)
    return {"mean_ms": float(x.mean()), "sdnn_ms": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            "rmssd_ms": float(np.sqrt(np.mean(np.diff(x) ** 2))) if len(x) > 1 else 0.0}


def neurokit_hrv(intervals_ms):
    """SDNN and RMSSD from NeuroKit2, in real milliseconds."""
    import neurokit2 as nk

    x = np.asarray(intervals_ms, dtype=float)
    if len(x) < 3 or not np.all(x > 0):
        return hand_hrv(x)
    scale = HUMAN_BEAT_MS / float(np.median(x))
    beats_ms = np.concatenate([[0.0], np.cumsum(x * scale)])
    peaks = np.round(beats_ms * SAMPLING_RATE / 1000).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # short windows make NeuroKit2 chatty
        h = nk.hrv_time(peaks, sampling_rate=SAMPLING_RATE, show=False)
    return {"mean_ms": float(h["HRV_MeanNN"].iloc[0]) / scale,
            "sdnn_ms": float(h["HRV_SDNN"].iloc[0]) / scale,
            "rmssd_ms": float(h["HRV_RMSSD"].iloc[0]) / scale}


def correct_ectopic(intervals_ms, k=4.0, max_share=0.15):
    """Hospital HRV cleans out ectopic beats (single odd heartbeats) before computing stats.
    Same here: if only a few steps in the window are far from the window's typical step,
    treat them as hiccups and replace them with the median. Many odd steps = real choppiness, kept."""
    x = np.asarray(intervals_ms, dtype=float).copy()
    if len(x) < 5:
        return x, 0
    m = float(np.median(x))
    mad = float(np.median(np.abs(x - m)))
    limit = k * max(mad * 1.4826, 0.02 * m)  # 1.4826 x MAD ~ 1 standard deviation; floor at 2% of median
    odd = np.abs(x - m) > limit
    n_odd = int(odd.sum())
    if 0 < n_odd <= max(1, int(max_share * len(x))):
        x[odd] = m
        return x, n_odd
    return x, 0
