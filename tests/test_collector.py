import json

from fastapi.testclient import TestClient

from flatline.collector import DB, create_app, load_recording, replay


def fake_recording(tmp_path, run="r1"):
    d = tmp_path / run
    d.mkdir()
    for rank in (0, 1):
        with open(d / f"rank{rank}.jsonl", "w") as f:
            for step in range(1, 21):
                t = 1000 + step * 0.14
                f.write(json.dumps({"type": "step", "run": run, "rank": rank, "gpu": rank, "step": step, "t": t,
                                    "total_ms": 140.0, "fwd_ms": 16.0, "bwd_ms": 110.0, "opt_ms": 14.0}) + "\n")
            for sec in range(3):
                f.write(json.dumps({"type": "gpu", "run": run, "rank": rank, "gpu": rank, "t": 1000 + sec,
                                    "temp_c": 70, "reasons": ["power_cap"], "mem_used_mb": 2400,
                                    "our_mem_mb": 1700, "cpu_pct": 50.0}) + "\n")
    return d


def test_insert_and_no_duplicate_steps(tmp_path):
    db = DB(str(tmp_path / "f.db"))
    recs = load_recording(fake_recording(tmp_path))
    db.insert(recs)
    db.insert([r for r in recs if r["type"] == "step"])  # re-sent steps must not duplicate
    assert db.counts("r1") == {"steps": 40, "gpu_readings": 6, "ranks": 2}
    assert db.gpu_stats("r1")[0]["reasons"] == ["power_cap"]


def test_replay_gives_same_rows_every_time(tmp_path):
    rec = fake_recording(tmp_path)
    db1, db2 = DB(str(tmp_path / "a.db")), DB(str(tmp_path / "b.db"))
    replay(str(rec), db1.insert, speed=0)
    replay(str(rec), db2.insert, speed=0)
    assert db1.steps("r1") == db2.steps("r1")
    assert db1.gpu_stats("r1") == db2.gpu_stats("r1")


def test_api_saves_and_streams(tmp_path):
    client = TestClient(create_app(str(tmp_path / "api.db")))
    batch = load_recording(fake_recording(tmp_path))[:5]
    with client.websocket_connect("/live") as ws:
        assert client.post("/records", json=batch).json()["saved"] == 5
        assert ws.receive_json() == batch
    assert client.get("/runs").json() == ["r1"]
