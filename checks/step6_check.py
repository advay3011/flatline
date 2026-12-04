"""Step 6 check: all 4 detectors on the same run, side by side.

Kaggle:  !python checks/step6_check.py --run-id s5-contention
Offline: python checks/step6_check.py --sim contention   (fake run, for testing only)
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # find flatline/ without installing

from flatline.collector import load_recording
from flatline.detect import FlatlineConfig, detect, hang_watchdog, threshold_detector, true_onset


def grade(alerts, label, window=20):
    kind = label.get("kind", "none")
    if kind == "none":
        return {"caught": None, "delay": None, "wrong_gpu": 0, "false": len(alerts)}
    sick, s0, s1 = label["rank"], label["start_step"], label["end_step"]
    in_fault = lambda a: s0 <= a["step"] <= s1 + window - 1
    hits = [a for a in alerts if in_fault(a) and a["rank"] == sick]
    return {"caught": hits[0]["step"] if hits else None,
            "wrong_gpu": sum(1 for a in alerts if in_fault(a) and a["rank"] != sick),
            "false": sum(1 for a in alerts if not in_fault(a))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--sim")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    if a.sim:
        from flatline.sim import labels_for, make_run
        recs, label = make_run(a.sim, seed=a.seed), labels_for(a.sim)
    else:
        run_dir = os.path.join(a.out_dir, a.run_id)
        recs, label = load_recording(run_dir), json.load(open(os.path.join(run_dir, "labels.json")))

    onset = true_onset(recs, label)
    kind = label.get("kind", "none")
    print(f"===== STEP 6 CHECK: {'SIMULATED ' if a.sim else ''}run '{a.sim or a.run_id}' =====")
    print(f"Answer key: {kind}" + (f" on GPU {label['rank']}, launched step {label['start_step']}, "
                                   f"actually started hurting at step {onset}" if kind != "none" else ""))
    detectors = {
        "Hang watchdog": hang_watchdog(recs),
        "Tuned threshold (step times only)": threshold_detector(recs),
        "Flatline without rhythm stats": detect(recs, FlatlineConfig(rhythm=False)),
        "Full Flatline": detect(recs, FlatlineConfig(rhythm=True)),
    }
    print(f"\n{'Detector':<36} {'Caught at':>10} {'Steps after onset':>18} {'Wrong GPU':>10} {'False alarms':>13}")
    for name, alerts in detectors.items():
        g = grade(alerts, label)
        delay = "" if g["caught"] is None or onset is None else g["caught"] - onset
        caught = "n/a" if kind == "none" else (g["caught"] or "missed")
        print(f"{name:<36} {str(caught):>10} {str(delay):>18} {g['wrong_gpu']:>10} {g['false']:>13}")
    full = detectors["Full Flatline"]
    if full:
        x = full[0]
        print(f"\nFirst Flatline alert: GPU {x['rank']} at step {x['step']}, {x['slower_pct']}% slower, "
              f"{x['sick_steps']} sick steps, others wait {x['wait_ms']} ms/step "
              f"(est. ${x['est_usd_per_hour']}/hour at the example GPU price), NEWS2 {x['total']} {x['scores']}")


    if full and kind != "none":
        s0, s1 = label["start_step"], label["end_step"] + 19
        false = [x for x in full if not (s0 <= x["step"] <= s1 and x["rank"] == label["rank"])]
    else:
        false = full
    if false:
        print("\nFull Flatline false alarms (step, GPU, % slower, scores):")
        for x in false:
            print(f"  step {x['step']:>4}  GPU {x['rank']}  {x['slower_pct']:>6}%  {x['scores']}")


if __name__ == "__main__":
    main()
