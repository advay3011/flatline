"""Step 4 check: did the fault land where the answer key says?

Kaggle:  !python checks/step4_check.py --run-id slow1
"""

import argparse
import os as _os
import sys

sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # find flatline/ without installing
import json
import os
import statistics as st

from flatline.collector import load_recording


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def fmt(x, unit=""):
    return "n/a" if x is None else f"{x:.1f}{unit}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-dir", default="runs")
    a = ap.parse_args()

    run_dir = os.path.join(a.out_dir, a.run_id)
    label = json.load(open(os.path.join(run_dir, "labels.json")))
    recs = load_recording(run_dir)
    steps = [r for r in recs if r["type"] == "step"]
    gpus = [r for r in recs if r["type"] == "gpu"]
    ranks = sorted({r["rank"] for r in steps})

    print(f"===== STEP 4 CHECK: run '{a.run_id}' =====")
    if label["kind"] == "none":
        print("Answer key: no fault (healthy run)")
        return
    s0, s1, sick = label["start_step"], label["end_step"], label["rank"]
    print(f"Answer key: {label['kind']} on GPU {sick}, steps {s0} to {s1}"
          + (f", severity {label['severity']:.0%}" if label.get("severity") else ""))

    # time window of the fault, from the sick rank's own step timestamps
    sick_t = {r["step"]: r["t"] for r in steps if r["rank"] == sick}
    t0, t1 = sick_t.get(s0), sick_t.get(s1)

    def phase_step(step):
        return "before" if step < s0 else ("during" if step <= s1 else "after")

    def phase_t(t):
        if t0 is None or t < t0:
            return "before"
        return "during" if t1 is None or t <= t1 else "after"

    print(f"\n{'':>8} {'phase':>7} | {'total ms':>9} {'fwd ms':>8} {'bwd ms':>8} | {'temp C':>7} {'clock':>7} "
          f"{'power W':>8} {'busy %':>7} {'extra MB':>9} {'CPU %':>6} | reasons")
    result = {}
    for rank in ranks:
        for ph in ("before", "during", "after"):
            ss = [r for r in steps if r["rank"] == rank and phase_step(r["step"]) == ph and r["step"] > 10]
            gg = [r for r in gpus if r["rank"] == rank and phase_t(r["t"]) == ph]
            extra = [r["mem_used_mb"] - r["our_mem_mb"] for r in gg
                     if r.get("mem_used_mb") is not None and r.get("our_mem_mb") is not None]
            reasons = sorted({x for r in gg for x in (r.get("reasons") or [])})
            row = dict(total=med([r["total_ms"] for r in ss]), fwd=med([r["fwd_ms"] for r in ss]),
                       bwd=med([r["bwd_ms"] for r in ss]), temp=med([r.get("temp_c") for r in gg]),
                       clock=med([r.get("sm_clock_mhz") for r in gg]), power=med([r.get("power_w") for r in gg]),
                       busy=med([r.get("util_pct") for r in gg]), extra=med(extra), cpu=med([r.get("cpu_pct") for r in gg]))
            result[(rank, ph)] = row
            tag = "SICK" if rank == sick else "ok"
            print(f"GPU {rank:<2}{tag:>4} {ph:>7} | {fmt(row['total']):>9} {fmt(row['fwd']):>8} {fmt(row['bwd']):>8} | "
                  f"{fmt(row['temp']):>7} {fmt(row['clock']):>7} {fmt(row['power']):>8} {fmt(row['busy']):>7} "
                  f"{fmt(row['extra']):>9} {fmt(row['cpu']):>6} | {', '.join(reasons) or '-'}")

    before, during = result[(sick, "before")], result[(sick, "during")]
    if before["total"] and during["total"]:
        slowdown = during["total"] / before["total"] - 1
        print(f"\nWhole job slowed down by {slowdown:.0%} during the fault (every GPU waits for the sick one)")
        if label.get("severity") and label["kind"] == "slow":
            ok = abs(slowdown - label["severity"]) <= 0.05
            print(f"Setting was {label['severity']:.0%} -> {'within 5%, PASS' if ok else 'more than 5% off, send to Claude'}")
    if before["fwd"] and during["fwd"]:
        others = [result[(r, 'during')]['fwd'] for r in ranks if r != sick and result[(r, 'during')]['fwd']]
        print(f"Forward (own work) on the sick GPU: {before['fwd']:.1f} -> {during['fwd']:.1f} ms; "
              f"healthy GPUs during: {', '.join(f'{x:.1f}' for x in others) or 'n/a'} ms")


if __name__ == "__main__":
    main()
