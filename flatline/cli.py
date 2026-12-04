"""Flatline command line.

flatline collector [--port 8765] [--db runs/flatline.db]
flatline replay runs/<run-id> [--speed 10] [--to URL | --db runs/flatline.db] [--as NEW_RUN_ID]
flatline stats <run-id> [--db runs/flatline.db]
"""

import argparse
import json


def main(argv=None):
    p = argparse.ArgumentParser(prog="flatline")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collector", help="start the collector server")
    c.add_argument("--port", type=int, default=8765)
    c.add_argument("--host", default="0.0.0.0")
    c.add_argument("--db", default="runs/flatline.db")

    r = sub.add_parser("replay", help="replay a recording")
    r.add_argument("run_dir")
    r.add_argument("--speed", type=float, default=10.0, help="1 = real time, 10 = 10x faster, 0 = instant")
    r.add_argument("--to", help="collector URL, e.g. http://localhost:8765/records")
    r.add_argument("--db", default="runs/flatline.db")
    r.add_argument("--as", dest="as_run", help="save under a new run id")

    s = sub.add_parser("stats", help="how much of a run is in the database")
    s.add_argument("run")
    s.add_argument("--db", default="runs/flatline.db")

    a = p.parse_args(argv)

    if a.cmd == "collector":
        import uvicorn
        from flatline.collector import create_app
        uvicorn.run(create_app(a.db), host=a.host, port=a.port, log_level="warning")

    elif a.cmd == "replay":
        from flatline.collector import DB, replay
        if a.to:
            import requests
            def sink(batch):
                requests.post(a.to, json=batch, timeout=5)
        else:
            db = DB(a.db)
            sink = db.insert
        n = replay(a.run_dir, sink, speed=a.speed, run_id=a.as_run)
        print(f"Replayed {n} records from {a.run_dir}" + (f" as run '{a.as_run}'" if a.as_run else ""))

    elif a.cmd == "stats":
        from flatline.collector import DB
        print(json.dumps(DB(a.db).counts(a.run)))


if __name__ == "__main__":
    main()
