"""Replay a recording as if it were live. Same recording in = same records out.

flatline replay runs/step2 --speed 10                      (into the local database)
flatline replay runs/step2 --to http://localhost:8765/records   (into a running collector)
"""

import glob
import json
import os
import time


def load_recording(run_dir):
    """All rank files of a run, merged and sorted by time (ties broken the same way every time)."""
    recs = []
    for f in sorted(glob.glob(os.path.join(run_dir, "rank*.jsonl"))):
        with open(f) as fh:
            recs += [json.loads(line) for line in fh if line.strip()]
    recs.sort(key=lambda r: (r["t"], r["rank"], r["type"], r.get("step", 0)))
    return recs


def replay(run_dir, sink, speed=10.0, run_id=None, batch_seconds=1.0):
    """Feed a recording to `sink(batch)` in 1-second batches. speed=0 means as fast as possible."""
    recs = load_recording(run_dir)
    if not recs:
        return 0
    if run_id:
        recs = [dict(r, run=run_id) for r in recs]
    t0, batch, batch_start, sent = recs[0]["t"], [], recs[0]["t"], 0
    wall0 = time.time()
    for r in recs:
        if r["t"] - batch_start >= batch_seconds and batch:
            if speed > 0:  # wait until this moment of the recording, sped up
                delay = (batch_start - t0) / speed - (time.time() - wall0)
                if delay > 0:
                    time.sleep(delay)
            sink(batch)
            sent += len(batch)
            batch, batch_start = [], r["t"]
        batch.append(r)
    if batch:
        sink(batch)
        sent += len(batch)
    return sent
