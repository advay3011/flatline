"""The 3 detectors Flatline is graded against (DET-05)."""

import statistics as st
from collections import defaultdict


def _steps_by_rank(recs):
    by = defaultdict(list)
    for r in recs:
        if r["type"] == "step":
            by[r["rank"]].append(r)
    for k in by:
        by[k].sort(key=lambda x: x["step"])
    return by


def hang_watchdog(recs, timeout_s=30.0, warmup=50):
    """What most teams have today: only alarms if a GPU stops reporting steps entirely."""
    alerts = []
    for rank, ss in _steps_by_rank(recs).items():
        for a, b in zip(ss, ss[1:]):
            if b["step"] > warmup and b["t"] - a["t"] > timeout_s:
                alerts.append({"step": b["step"], "t": b["t"], "rank": rank, "kind": "hang"})
    return alerts


def threshold_detector(recs, x=1.2, k=5, window=20, warmup=50):
    """The obvious simple fix: flag a GPU whose median own work is over X times its peers' for K steps in a row.
    Step times only: no GPU stats, no rhythm."""
    by = _steps_by_rank(recs)
    ranks = sorted(by)
    common = sorted(set.intersection(*[{s["step"] for s in by[r]} for r in ranks]))
    fwd = {r: {s["step"]: s["fwd_ms"] for s in by[r]} for r in ranks}
    t = {s["step"]: s["t"] for s in by[ranks[0]]}
    alerts, streak, open_ep = [], defaultdict(int), defaultdict(bool)
    for i in range(window, len(common) + 1):
        nums = common[i - window:i]
        step = nums[-1]
        if step <= warmup:
            continue
        med = {r: st.median(fwd[r][n] for n in nums) for r in ranks}
        for r in ranks:
            peers = [med[p] for p in ranks if p != r]
            ratio = med[r] / st.median(peers) if peers and st.median(peers) else 1.0
            streak[r] = streak[r] + 1 if ratio > x else 0
            if streak[r] >= k and not open_ep[r]:
                alerts.append({"step": step, "t": t.get(step), "rank": r, "ratio": round(ratio, 3)})
                open_ep[r] = True
            if streak[r] == 0:
                open_ep[r] = False
    return alerts
