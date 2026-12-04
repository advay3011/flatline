"""Flatline Step 6: the detector. Decides when it's really time to sound the alarm.

Reads the medical layer's NEWS2 scores (Step 5) and adds 3 rules:
  hold:      a GPU must look sick for `hold` scored steps in a row
  stand out: its NEWS2 total must beat every other GPU's by `margin` points
  all slow:  if every GPU looks sick at once, it's not 1 sick GPU, so no alarm
Plus: no alarms in the first `warmup` steps. 1 alert per episode.
Clue-only signals (a lower clock) can't fire an alarm alone: the GPU must also show a real problem.
Found on real T4s: healthy GPUs' clocks bounce at the power cap, so clock alone gave false alarms.
"""

from dataclasses import dataclass, field

from flatline.medical import BANDS, analyze_run

CLUE_ONLY = ("clock_drop",)  # explains why a GPU is slow, but isn't proof that it is slow


@dataclass
class FlatlineConfig:
    rhythm: bool = True        # False = "Flatline without rhythm stats" (same code, RMSSD removed)
    hold: int = 5
    margin: int = 3
    warmup: int = 50
    window: int = 20
    gpu_hour_usd: float = 2.0  # example price, only used for the cost estimate in the alert text
    bands: dict = field(default_factory=lambda: {k: list(v) for k, v in BANDS.items()})


def _alert(entry, rank, cfg, streak, n_gpus):
    r = entry["ranks"][rank]
    ev, news = r["evidence"], r["news2"]
    # Describe the last few steps, not the whole 20-step window (which is mostly healthy when the alarm fires early)
    slower = (ev.get("recent_lag") or r["signals"]["lag"] or 1.0) - 1.0
    wait_ms = ev.get("recent_wait_ms") or (r["signals"]["wait_share"] or 0.0) * (ev["total_ms"] or 0.0)
    # Estimated cost: every other GPU idles for wait_ms each step while it waits for this one
    usd_per_hour = (n_gpus - 1) * cfg.gpu_hour_usd * (wait_ms / ev["total_ms"]) if ev["total_ms"] else 0.0
    return {"step": entry["step"], "t": entry["t"], "rank": rank, "level": news["level"],
            "single_3": news["single_3"], "total": news["total"], "scores": news["scores"],
            "slower_pct": round(100 * slower, 1), "sick_steps": streak, "wait_ms": round(wait_ms, 1),
            "est_usd_per_hour": round(usd_per_hour, 2), "evidence": ev}


def _sick(news):
    """NEWS2 says alert AND at least 1 non-clue signal is above 0."""
    real = any((v or 0) > 0 for k, v in news["scores"].items() if k not in CLUE_ONLY)
    return news["alert"] and real


def detect(recs, cfg: FlatlineConfig = None, analysis=None):
    """Returns the list of alerts for a recording. `analysis` lets callers reuse analyze_run output."""
    cfg = cfg or FlatlineConfig()
    res = analysis if analysis is not None else analyze_run(recs, window=cfg.window, rhythm=cfg.rhythm,
                                                            bands=cfg.bands, warmup=cfg.warmup)
    alerts, streak, open_ep = [], {}, {}
    for e in res:
        if e["step"] <= cfg.warmup:
            continue
        ranks = list(e["ranks"])
        totals = {r: e["ranks"][r]["news2"]["total"] for r in ranks}
        sick_now = {r: _sick(e["ranks"][r]["news2"]) for r in ranks}
        everyone = all(sick_now.values()) and len(ranks) > 1
        for r in ranks:
            others = [totals[p] for p in ranks if p != r]
            stands_out = not others or totals[r] >= max(others) + cfg.margin
            candidate = sick_now[r] and stands_out and not everyone
            streak[r] = streak.get(r, 0) + 1 if candidate else 0
            if streak[r] >= cfg.hold and not open_ep.get(r):
                alerts.append(_alert(e, r, cfg, streak[r], len(ranks)))
                open_ep[r] = True
            if streak[r] == 0:
                open_ep[r] = False  # episode over; a new one can alert again
    return alerts
