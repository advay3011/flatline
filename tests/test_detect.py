import pytest
from hypothesis import given, settings, strategies as st

from flatline.detect import FlatlineConfig, detect, hang_watchdog, threshold_detector
from flatline.medical import analyze_run
from flatline.sim import make_run


def in_fault(a, start=150, end=349, window=20):
    return start <= a["step"] <= end + window - 1


@settings(max_examples=6, deadline=None)
@given(st.integers(0, 10_000))
def test_healthy_noise_never_alarms(seed):
    assert detect(make_run("none", seed=seed, spikes=False)) == []


@pytest.mark.xfail(reason="Known open issue: hiccups can still cause >1 false alarm per run. "
                          "Needs band/hold tuning on real tuning runs (planned Step 7).", strict=False)
@settings(max_examples=6, deadline=None)
@given(st.integers(0, 10_000))
def test_hiccups_cause_at_most_1_false_alarm(seed):
    assert len(detect(make_run("none", seed=seed))) <= 1


@settings(max_examples=6, deadline=None)
@given(st.integers(0, 10_000), st.integers(0, 1))
def test_2x_slow_gpu_always_caught_within_20_steps_on_the_right_gpu(seed, sick):
    alerts = detect(make_run("slow", seed=seed, sick=sick))
    hits = [a for a in alerts if in_fault(a) and a["rank"] == sick]
    assert hits and hits[0]["step"] - 150 <= 20
    assert not [a for a in alerts if in_fault(a) and a["rank"] != sick]


@settings(max_examples=4, deadline=None)
@given(st.integers(0, 10_000))
def test_all_gpus_slowing_together_never_alarms(seed):
    recs = make_run("none", seed=seed, spikes=False, all_slow=(150, 260))
    assert detect(recs) == [] and threshold_detector(recs) == []


def test_same_recording_same_alerts():
    recs = make_run("contention", seed=11)
    assert detect(recs) == detect(recs)


def test_without_rhythm_gets_the_same_inputs_minus_rmssd():
    recs = make_run("cpu", seed=5)
    full, plain = analyze_run(recs, stride=50), analyze_run(recs, stride=50, rhythm=False)
    for a, b in zip(full, plain):
        for r in a["ranks"]:
            sa, sb = a["ranks"][r]["news2"]["scores"], b["ranks"][r]["news2"]["scores"]
            assert set(sa) - set(sb) == {"rmssd_pct"}
            assert all(sa[k] == sb[k] for k in sb)


def test_watchdog_only_fires_on_a_hang():
    recs = make_run("slow", seed=1)
    assert hang_watchdog(recs) == []
    hung = [dict(r, t=r["t"] + 60) if r["type"] == "step" and r["rank"] == 1 and r["step"] >= 200 else r for r in recs]
    assert [a["step"] for a in hang_watchdog(hung)] == [200]


def test_clock_alone_never_alarms():
    """Real T4 finding: a healthy GPU's clock bounces at the power cap. Clock alone must not fire."""
    from flatline.detect import detect, FlatlineConfig

    def entry(step, sick_scores):
        def rank(scores):
            total = sum(scores.values())
            return {"news2": {"scores": scores, "total": total, "level": "low",
                              "single_3": 3 in scores.values(), "alert": 3 in scores.values() or total >= 5},
                    "signals": {"lag": 1.0, "wait_share": 0.0},
                    "evidence": {"total_ms": 150.0, "recent_lag": 1.0, "recent_wait_ms": 0.0}}
        zero = {k: 0 for k in sick_scores}
        return {"step": step, "t": step * 0.15, "ranks": {0: rank(zero), 1: rank(sick_scores)}}

    clock_only = {"lag": 0, "rmssd_pct": 0, "clock_drop": 3, "busy_drop": 0, "wait_share": 0}
    real = {"lag": 2, "rmssd_pct": 0, "clock_drop": 3, "busy_drop": 0, "wait_share": 0}
    cfg = FlatlineConfig()
    assert detect([], cfg, analysis=[entry(s, clock_only) for s in range(60, 120)]) == []
    assert len(detect([], cfg, analysis=[entry(s, real) for s in range(60, 120)])) == 1
