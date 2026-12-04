"""Step 2 check: summarize what the monitor recorded for a run.

Kaggle:  !python checks/step2_summary.py --run-id step2
"""

import argparse
import os as _os
import sys

sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # find flatline/ without installing
import glob
import json
import os
import statistics as st


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 1) if xs else "n/a"


def rng(xs):
    xs = [x for x in xs if x is not None]
    return f"{min(xs)} to {max(xs)}" if xs else "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="dev")
    ap.add_argument("--out-dir", default="runs")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.out_dir, args.run_id, "rank*.jsonl")))
    if not files:
        print(f"No recordings found in {args.out_dir}/{args.run_id}/")
        return

    print(f"===== STEP 2 SUMMARY: run '{args.run_id}' =====")
    ok = True
    for f in files:
        recs = [json.loads(line) for line in open(f)]
        steps = [r for r in recs if r["type"] == "step"]
        gpus = [r for r in recs if r["type"] == "gpu"]
        rank = recs[0]["rank"] if recs else "?"
        extra = [r["mem_used_mb"] - r["our_mem_mb"] for r in gpus
                 if r.get("mem_used_mb") is not None and r.get("our_mem_mb") is not None]
        reasons = sorted({x for r in gpus for x in (r.get("reasons") or [])})
        print(f"\nrank {rank}  ({os.path.basename(f)})")
        print(f"  step records: {len(steps)}   GPU readings: {len(gpus)}")
        print(f"  median ms   total {med([r['total_ms'] for r in steps])} | forward {med([r['fwd_ms'] for r in steps])}"
              f" | backward {med([r['bwd_ms'] for r in steps])} | update {med([r['opt_ms'] for r in steps])}")
        print(f"  temp C {rng([r.get('temp_c') for r in gpus])} | clock MHz {rng([r.get('sm_clock_mhz') for r in gpus])}"
              f" | power W median {med([r.get('power_w') for r in gpus])} | busy % median {med([r.get('util_pct') for r in gpus])}")
        print(f"  memory MB: GPU total median {med([r.get('mem_used_mb') for r in gpus])} | ours median"
              f" {med([r.get('our_mem_mb') for r in gpus])} | extra (not ours) median {med(extra)}")
        print(f"  CPU % median {med([r.get('cpu_pct') for r in gpus])} | slowdown reasons seen: {', '.join(reasons) or 'none'}")
        if not steps or not gpus:
            ok = False
    print("\nRESULT: " + ("monitor recorded steps and GPU stats on every rank" if ok else
                          "something is missing above. Send this to Claude"))


if __name__ == "__main__":
    main()
