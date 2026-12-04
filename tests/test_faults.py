import json

from flatline.faults import FaultPlan, make_schedule, read_labels, write_labels


def test_same_seed_same_plan():
    assert make_schedule(42, 4, 1700) == make_schedule(42, 4, 1700)


def test_different_seeds_vary():
    plans = [make_schedule(s, 4, 1700) for s in range(30)]
    assert len({p.kind for p in plans}) > 1 and len({p.rank for p in plans}) > 1


def test_plan_stays_inside_the_run():
    for s in range(200):
        p = make_schedule(s, 2, 500)
        assert 0 <= p.rank < 2 and p.start_step > 60 and p.end_step <= 500 and p.steps >= 20


def test_active_window():
    p = FaultPlan("slow", 1, 100, 50, 0.3)
    assert not p.active(99) and p.active(100) and p.active(149) and not p.active(150)
    assert not FaultPlan().active(10)


def test_labels_round_trip(tmp_path):
    path = str(tmp_path / "r" / "labels.json")
    write_labels(path, FaultPlan("contention", 1, 200, 300, 0.0, 5), "r", 2, 1700)
    lab = read_labels(path)
    assert (lab["kind"], lab["rank"], lab["start_step"], lab["end_step"]) == ("contention", 1, 200, 499)
