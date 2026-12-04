"""NEWS2 structure: score each signal 0 to 3, add them up, apply the hospital alert rules.

NEWS2 (UK Royal College of Physicians): total 0-4 low, 5-6 medium, 7+ high, and any
single parameter scoring 3 triggers an urgent review even if the total is low.
"""

from .bands import BANDS, RHYTHM_SIGNALS, SIGNALS, band_score


def score(signals, bands=BANDS, rhythm=True):
    names = [s for s in SIGNALS if rhythm or s not in RHYTHM_SIGNALS]
    per = {s: band_score(s, signals.get(s), bands) for s in names}
    total = sum(per.values())
    any3 = any(v == 3 for v in per.values())
    level = "high" if total >= 7 else ("medium" if total >= 5 else "low")
    return {"scores": per, "total": total, "level": level, "single_3": any3,
            "alert": level == "high" or any3}
