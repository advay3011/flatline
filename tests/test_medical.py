import numpy as np
from hypothesis import given, settings, strategies as st

from flatline.medical import BANDS, analyze_run, hand_hrv, neurokit_hrv, read_run, score, write_run
from flatline.sim import labels_for, make_run


@settings(max_examples=40, deadline=None)
@given(st.lists(st.floats(5, 300), min_size=20, max_size=20))
def test_neurokit_rmssd_matches_our_math(xs):
    nk, ours = neurokit_hrv(xs), hand_hrv(xs)
    assert abs(nk["rmssd_ms"] - ours["rmssd_ms"]) <= 0.01 * ours["rmssd_ms"] + 0.02


@settings(max_examples=60, deadline=None)
@given(st.dictionaries(st.sampled_from(list(BANDS)), st.floats(0, 5), min_size=5, max_size=5),
       st.sampled_from(list(BANDS)), st.floats(0, 5))
def test_news2_never_drops_when_a_signal_gets_worse(sig, name, bump):
    worse = dict(sig, **{name: sig[name] + bump})
    assert score(worse)["total"] >= score(sig)["total"]


def test_news2_rules():
    assert score({k: 0 for k in BANDS})["level"] == "low"
    s = score({"lag": 1.35, "rmssd_pct": 0, "clock_drop": 0, "busy_drop": 0, "wait_share": 0})
    assert s["total"] == 3 and s["single_3"] and s["alert"]  # any single 3 alerts even with a low total
    s = score({"lag": 1.16, "rmssd_pct": 21, "clock_drop": 0.13, "busy_drop": 0, "wait_share": 0})
    assert s["total"] == 5 and s["level"] == "medium" and not s["alert"]


def test_healthy_run_never_alarms():
    res = analyze_run(make_run("none", seed=1, spikes=False), stride=5)
    assert not any(e["ranks"][r]["news2"]["alert"] for e in res for r in e["ranks"])


def test_slow_gpu_caught_on_the_right_gpu_within_20_steps():
    res = analyze_run(make_run("slow", seed=2, spikes=False), stride=1)
    first = {r: next((e["step"] for e in res if e["ranks"][r]["news2"]["alert"]), None) for r in (0, 1)}
    assert first[1] is not None and 150 <= first[1] <= 170 and first[0] is None


def test_rescaling_never_changes_which_gpu_scores_worst():
    recs = make_run("contention", seed=3)
    scaled = [dict(r, fwd_ms=r["fwd_ms"] * 2.5, bwd_ms=r["bwd_ms"] * 2.5, total_ms=r["total_ms"] * 2.5)
              if r["type"] == "step" else r for r in recs]
    a, b = analyze_run(recs, stride=25), analyze_run(scaled, stride=25)
    worst = lambda e: max(e["ranks"], key=lambda r: e["ranks"][r]["news2"]["total"])
    assert [worst(e) for e in a] == [worst(e) for e in b]


def test_wfdb_round_trip(tmp_path):
    recs = make_run("slow", seed=4)
    path = write_run(str(tmp_path), recs, labels=labels_for("slow"), alerts=[{"step": 160, "rank": 1, "level": "high"}])
    sig, names, notes = read_run(path)
    own1 = [r["fwd_ms"] for r in recs if r["type"] == "step" and r["rank"] == 1]
    assert names[:2] == ["GPU0_own_ms", "GPU1_own_ms"]
    assert np.allclose(sig[:, 1], own1, atol=0.05)
    assert [n for _, n in notes] == ["fault start: slow on GPU1", "alarm: GPU1 high", "fault end: slow on GPU1"]
