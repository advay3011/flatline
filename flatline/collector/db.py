"""The Flatline database: 1 SQLite file, 2 tables (steps, gpu_stats)."""

import json
import sqlite3

STEP_COLS = ["run", "rank", "gpu", "step", "t", "total_ms", "fwd_ms", "bwd_ms", "opt_ms"]
GPU_COLS = ["run", "rank", "gpu", "t", "temp_c", "sm_clock_mhz", "max_sm_clock_mhz", "power_w",
            "power_limit_w", "util_pct", "mem_used_mb", "our_mem_mb", "reasons", "processes", "cpu_pct"]

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS steps ({", ".join(STEP_COLS)}, PRIMARY KEY (run, rank, step));
CREATE TABLE IF NOT EXISTS gpu_stats ({", ".join(GPU_COLS)}, PRIMARY KEY (run, rank, t));
CREATE INDEX IF NOT EXISTS gpu_run_rank_t ON gpu_stats (run, rank, t);
"""


class DB:
    def __init__(self, path):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)

    def insert(self, records):
        """Save a batch from the monitor. Returns how many rows went in."""
        steps, gpus = [], []
        for r in records:
            if r.get("type") == "step":
                steps.append(tuple(r.get(c) for c in STEP_COLS))
            elif r.get("type") == "gpu":
                row = dict(r)
                if row.get("reasons") is not None:
                    row["reasons"] = json.dumps(row["reasons"])
                gpus.append(tuple(row.get(c) for c in GPU_COLS))
        with self.conn:
            # OR REPLACE: a replayed or re-sent step overwrites itself instead of duplicating
            self.conn.executemany(f"INSERT OR REPLACE INTO steps VALUES ({','.join('?' * len(STEP_COLS))})", steps)
            self.conn.executemany(f"INSERT OR REPLACE INTO gpu_stats VALUES ({','.join('?' * len(GPU_COLS))})", gpus)
        return len(steps) + len(gpus)

    def runs(self):
        return [r[0] for r in self.conn.execute("SELECT DISTINCT run FROM steps ORDER BY run")]

    def steps(self, run, since_step=0):
        cur = self.conn.execute(f"SELECT {','.join(STEP_COLS)} FROM steps WHERE run=? AND step>? ORDER BY step, rank",
                                (run, since_step))
        return [dict(zip(STEP_COLS, row)) for row in cur]

    def gpu_stats(self, run, since_t=0.0):
        cur = self.conn.execute(f"SELECT {','.join(GPU_COLS)} FROM gpu_stats WHERE run=? AND t>? ORDER BY t, rank",
                                (run, since_t))
        out = []
        for row in cur:
            d = dict(zip(GPU_COLS, row))
            if d["reasons"] is not None:
                d["reasons"] = json.loads(d["reasons"])
            out.append(d)
        return out

    def counts(self, run):
        s = self.conn.execute("SELECT COUNT(*) FROM steps WHERE run=?", (run,)).fetchone()[0]
        g = self.conn.execute("SELECT COUNT(*) FROM gpu_stats WHERE run=?", (run,)).fetchone()[0]
        ranks = self.conn.execute("SELECT COUNT(DISTINCT rank) FROM steps WHERE run=?", (run,)).fetchone()[0]
        return {"steps": s, "gpu_readings": g, "ranks": ranks}
