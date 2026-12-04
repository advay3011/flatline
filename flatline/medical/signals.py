"""Turn a window of recorded steps + GPU readings into the 5 signals, per GPU, GPU vs GPU.

Healthy T4s already hit their power cap, so every signal compares a GPU to its peers,
never to its own spec sheet.
"""

import statistics as st

from .hrv import correct_ectopic, hand_hrv, neurokit_hrv


def _med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def window_signals(win_steps, win_gpu, use_neurokit=True):
    """win_steps: {rank: [step records, oldest first]}, win_gpu: {rank: [gpu readings in the same time span]}.
    Returns {rank: {"signals": {...}, "hrv": {...}, "evidence": {...}}}."""
    ranks = sorted(win_steps)
    fwd = {r: [s["fwd_ms"] for s in win_steps[r]] for r in ranks}
    med_fwd = {r: _med(fwd[r]) for r in ranks}
    med_bwd = {r: _med([s["bwd_ms"] for s in win_steps[r]]) for r in ranks}
    med_total = {r: _med([s["total_ms"] for s in win_steps[r]]) for r in ranks}
    g = {r: win_gpu.get(r, []) for r in ranks}
    clock = {r: _med([x.get("sm_clock_mhz") for x in g[r]]) for r in ranks}
    busy = {r: _med([x.get("util_pct") for x in g[r]]) for r in ranks}

    out = {}
    for r in ranks:
        peers = [p for p in ranks if p != r]
        peer_fwd = _med([med_fwd[p] for p in peers])
        peer_bwd = _med([med_bwd[p] for p in peers])
        peer_clock = _med([clock[p] for p in peers])
        peer_busy = _med([busy[p] for p in peers])
        beats, n_ectopic = correct_ectopic(fwd[r])
        hrv = neurokit_hrv(beats) if use_neurokit else hand_hrv(beats)
        hrv["ectopic_fixed"] = n_ectopic
        sig = {
            "lag": med_fwd[r] / peer_fwd if peer_fwd else None,
            "rmssd_pct": 100 * hrv["rmssd_ms"] / peer_fwd if peer_fwd else None,
            "clock_drop": 1 - clock[r] / peer_clock if clock[r] and peer_clock else None,
            "busy_drop": peer_busy - busy[r] if busy[r] is not None and peer_busy is not None else None,
            # Others wait for a slow GPU inside their backward pass (DDP sync), so their backward grows
            "wait_share": max(0.0, (peer_bwd - med_bwd[r]) / med_total[r]) if peer_bwd and med_total[r] else None,
        }
        gg = g[r]
        extra = [x["mem_used_mb"] - x["our_mem_mb"] for x in gg
                 if x.get("mem_used_mb") is not None and x.get("our_mem_mb") is not None]
        recent = _med(fwd[r][-5:])
        peer_recent = _med([_med(fwd[p][-5:]) for p in peers])
        peer_recent_bwd = _med([_med([s["bwd_ms"] for s in win_steps[p][-5:]]) for p in peers])
        own_recent_bwd = _med([s["bwd_ms"] for s in win_steps[r][-5:]])
        evidence = {
            "recent_fwd_ms": recent, "recent_peer_fwd_ms": peer_recent,
            "recent_lag": recent / peer_recent if recent and peer_recent else None,
            "recent_wait_ms": max(0.0, peer_recent_bwd - own_recent_bwd) if peer_recent_bwd and own_recent_bwd else None,
            "fwd_ms": med_fwd[r], "peer_fwd_ms": peer_fwd, "bwd_ms": med_bwd[r], "total_ms": med_total[r],
            "clock_mhz": clock[r], "peer_clock_mhz": peer_clock, "busy_pct": busy[r], "peer_busy_pct": peer_busy,
            "temp_c": _med([x.get("temp_c") for x in gg]),
            "peer_temp_c": _med([_med([x.get("temp_c") for x in g[p]]) for p in peers]),
            "power_w": _med([x.get("power_w") for x in gg]),
            "extra_mem_mb": _med(extra),
            "own_cpu_pct": _med([x.get("own_cpu_pct") for x in gg]),
            "reasons": sorted({y for x in gg for y in (x.get("reasons") or [])}),
        }
        out[r] = {"signals": sig, "hrv": hrv, "evidence": evidence}
    return out
