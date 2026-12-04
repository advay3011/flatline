"""When did the fault ACTUALLY start hurting? (Not when its program was launched.)

Fair time-to-catch counts from here. Some faults take seconds to bite (the contention
program has to start up and grab memory first).
"""

import statistics as st


def true_onset(recs, label, ratio=1.10, run_len=3):
    if label.get("kind") in (None, "none"):
        return None
    sick, s0, s1 = label["rank"], label["start_step"], label["end_step"]
    by_rank = {}
    for r in recs:
        if r["type"] == "step":
            by_rank.setdefault(r["rank"], {})[r["step"]] = r
    mine = by_rank.get(sick, {})
    base_steps = [n for n in mine if 50 < n < s0]
    # Network faults don't change anyone's own work, so watch the whole step instead
    key = "total_ms" if label["kind"] == "network" else "fwd_ms"
    if not base_steps:
        return s0
    base = st.median(mine[n][key] for n in base_steps)
    run = 0
    for n in range(s0, s1 + 1):
        if n in mine and mine[n][key] > ratio * base:
            run += 1
            if run >= run_len:
                return n - run_len + 1
        else:
            run = 0
    return s0  # never clearly bit: fall back to the launch step
