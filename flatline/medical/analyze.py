"""Run the medical layer over a recording: every step, every GPU gets heart stats,
5 signals and a NEWS2 score from its last `window` steps."""

from collections import defaultdict

from .bands import BANDS
from .news2 import score
from .signals import window_signals


def split(recs):
    steps, gpu = defaultdict(dict), defaultdict(list)
    for r in recs:
        if r["type"] == "step":
            steps[r["rank"]][r["step"]] = r
        elif r["type"] == "gpu":
            gpu[r["rank"]].append(r)
    for rank in gpu:
        gpu[rank].sort(key=lambda x: x["t"])
    return steps, gpu


def analyze_run(recs, window=20, stride=1, rhythm=True, use_neurokit=True, bands=BANDS, warmup=0):
    """Returns 1 entry per scored step: {"step", "t", "ranks": {rank: {...}}}.
    rhythm=False is "Flatline without rhythm stats": same signals and rules, RMSSD dropped."""
    steps, gpu = split(recs)
    ranks = sorted(steps)
    if not ranks:
        return []
    common = sorted(set.intersection(*[set(steps[r]) for r in ranks]))
    out = []
    for i in range(window, len(common) + 1, stride):
        nums = common[i - window:i]
        if nums[-1] <= warmup:
            continue
        win_steps = {r: [steps[r][n] for n in nums] for r in ranks}
        t0 = min(win_steps[r][0]["t"] for r in ranks) - 1.0  # readings come once per second
        t1 = max(win_steps[r][-1]["t"] for r in ranks)
        win_gpu = {r: [x for x in gpu.get(r, []) if t0 <= x["t"] <= t1] for r in ranks}
        per = window_signals(win_steps, win_gpu, use_neurokit=use_neurokit and rhythm)
        for r in ranks:
            per[r]["news2"] = score(per[r]["signals"], bands=bands, rhythm=rhythm)
        out.append({"step": nums[-1], "t": t1, "ranks": per})
    return out
