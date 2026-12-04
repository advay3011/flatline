"""Step 5 check: run the medical layer on a recording and show what it sees.

Kaggle:  !python checks/step5_check.py --run-id f-contention
Offline: python checks/step5_check.py --sim contention     (fake run shaped like Kaggle, for testing only)
"""

import argparse
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # find flatline/ without installing

from flatline.collector import load_recording
from flatline.medical import SIGNALS, analyze_run, read_run, write_run


def first_alert(res, rank, after=0):
    return next((e["step"] for e in res if e["step"] >= after and e["ranks"][rank]["news2"]["alert"]), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--sim", help="kind of fake run instead of a real one")
    ap.add_argument("--warmup", type=int, default=50, help="no alerts in the first N steps")
    a = ap.parse_args()

    if a.sim:
        from flatline.sim import labels_for, make_run
        recs, label = make_run(a.sim, seed=7), labels_for(a.sim)
        run_dir = os.path.join(a.out_dir, f"sim-{a.sim}")
    else:
        run_dir = os.path.join(a.out_dir, a.run_id)
        recs = load_recording(run_dir)
        label = json.load(open(os.path.join(run_dir, "labels.json")))

    full = analyze_run(recs, warmup=a.warmup)
    plain = analyze_run(recs, warmup=a.warmup, rhythm=False)
    ranks = sorted(full[0]["ranks"])
    kind = label.get("kind", "none")
    print(f"===== STEP 5 CHECK: {'SIMULATED ' if a.sim else ''}run '{a.sim or a.run_id}' =====")
    print(f"Answer key: {kind}" + (f" on GPU {label['rank']}, steps {label['start_step']} to {label['end_step']}" if kind != "none" else ""))

    window = 20

    def in_fault(step):  # the window ending at this step holds at least 1 sick step
        return kind != "none" and label["start_step"] <= step <= label["end_step"] + window - 1

    print(f"\n{'':>6} {'phase':>7} | " + " ".join(f"{s:>10}" for s in SIGNALS) + " | NEWS2 max | alerts")
    for r in ranks:
        for ph in ("healthy", "fault"):
            es = [e for e in full if in_fault(e["step"]) == (ph == "fault")]
            if not es:
                continue
            row = [st.median([x for x in (e["ranks"][r]["signals"][s] for e in es) if x is not None] or [0]) for s in SIGNALS]
            mx = max(e["ranks"][r]["news2"]["total"] for e in es)
            n_alert = sum(e["ranks"][r]["news2"]["alert"] for e in es)
            tag = "SICK" if kind != "none" and r == label["rank"] else "ok"
            print(f"GPU {r} {tag:>4} {ph:>7} | " + " ".join(f"{v:>10.3f}" for v in row) + f" | {mx:>9} | {n_alert}")

    healthy_alerts = sum(e["ranks"][r]["news2"]["alert"] for e in full for r in ranks if not in_fault(e["step"]))
    print(f"\nFalse alarms outside the fault: {healthy_alerts} scored steps")
    if kind != "none":
        sick, s0 = label["rank"], label["start_step"]
        f1, p1 = first_alert(full, sick, s0), first_alert(plain, sick, s0)
        wrong = [r for r in ranks if r != sick and any(in_fault(e["step"]) and e["ranks"][r]["news2"]["alert"] for e in full)]
        print(f"Full Flatline caught GPU {sick} at step {f1} ({'not caught' if f1 is None else f'{f1 - s0} steps after the fault started'})")
        print(f"Without rhythm stats:       step {p1} ({'not caught' if p1 is None else f'{p1 - s0} steps after'})")
        print(f"Healthy GPUs wrongly flagged during the fault: {wrong or 'none'}")
        alerts = [{"step": f1, "rank": sick, "level": "alert"}] if f1 else []
    else:
        alerts = []
    path = write_run(run_dir, recs, labels=label, alerts=alerts)
    sig, names, notes = read_run(path)
    print(f"\nWFDB heart recording: {path}.hea/.dat/.atr  ({sig.shape[0]} beats, signals {names})")
    print(f"Notes inside it: {[n for _, n in notes]}")


if __name__ == "__main__":
    main()
