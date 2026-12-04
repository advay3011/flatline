"""Save a run as a real PhysioNet WFDB heart recording, and read it back.

Signals: each GPU's own work per step (its "heartbeat interval", in ms), plus the whole step.
Annotations: where the fault started and ended (answer key) and where alarms went off.
"""

import os
import warnings

import numpy as np
import wfdb

from .analyze import split


def write_run(run_dir, recs, labels=None, alerts=None, name="flatline"):
    steps, _ = split(recs)
    ranks = sorted(steps)
    common = sorted(set.intersection(*[set(steps[r]) for r in ranks]))
    cols = [[steps[r][n]["fwd_ms"] for n in common] for r in ranks]
    cols.append([steps[ranks[0]][n]["total_ms"] for n in common])
    sig = np.array(cols, dtype=float).T
    names = [f"GPU{r}_own_ms" for r in ranks] + ["step_total_ms"]
    fs = 1000.0 / float(np.median(sig[:, -1]))  # 1 sample per step
    out_dir = os.path.join(run_dir, "wfdb")
    os.makedirs(out_dir, exist_ok=True)
    wfdb.wrsamp(name, fs=round(fs, 4), units=["ms"] * len(names), sig_name=names,
                p_signal=sig, fmt=["16"] * len(names), write_dir=out_dir)

    notes = []  # (step, text)
    if labels and labels.get("kind") not in (None, "none"):
        notes.append((labels["start_step"], f"fault start: {labels['kind']} on GPU{labels['rank']}"))
        notes.append((labels["end_step"], f"fault end: {labels['kind']} on GPU{labels['rank']}"))
    for a in alerts or []:
        notes.append((a["step"], f"alarm: GPU{a['rank']} {a.get('level', '')}".strip()))
    index = {n: i for i, n in enumerate(common)}
    notes = sorted((index[s], txt) for s, txt in notes if s in index)
    if notes:
        wfdb.wrann(name, "atr", sample=np.array([s for s, _ in notes]), symbol=['"'] * len(notes),
                   aux_note=[t for _, t in notes], write_dir=out_dir)
    return os.path.join(out_dir, name)


def read_run(record_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # newer wfdb renamed these; the old names still work
        rec = wfdb.rdrecord(record_path)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            ann = wfdb.rdann(record_path, "atr")
        notes = list(zip(ann.sample.tolist(), ann.aux_note))
    except FileNotFoundError:
        notes = []
    return rec.p_signal, rec.sig_name, notes
