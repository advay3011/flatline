"""The band table: raw signal value -> score 0 to 3. Edges are [score 1, score 2, score 3].

First edges come from the Kaggle dev runs in Step 4. The eval harness (Step 7)
re-tunes them on the tuning set only, never on test runs.
"""

BANDS = {
    "lag":        [1.08, 1.15, 1.30],  # own work ÷ peers' own work
    "rmssd_pct":  [8.0, 20.0, 40.0],   # choppiness: RMSSD as % of peers' typical own work
    "clock_drop": [0.12, 0.20, 0.30],  # how much lower its clock is than peers' (healthy T4s differ up to ~10%)
    "busy_drop":  [4.0, 7.0, 10.0],    # points less busy than peers (healthy pairs differ <=3; network fault 88 vs 100)
    "wait_share": [0.04, 0.08, 0.15],  # how long peers wait for it, as a share of the step
}

SIGNALS = tuple(BANDS)
RHYTHM_SIGNALS = ("rmssd_pct",)  # dropped in "Flatline without rhythm stats"


def band_score(name, value, bands=BANDS):
    if value is None:
        return 0
    edges = bands[name]
    return sum(value >= e for e in edges)
