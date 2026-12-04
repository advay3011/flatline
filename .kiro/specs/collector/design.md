# Design: Collector (Step 3)

## Files
| File | Job |
|---|---|
| `flatline/collector/db.py` | SQLite (WAL mode): `steps` keyed by (run, rank, step), `gpu_stats` indexed by (run, rank, t) |
| `flatline/collector/app.py` | FastAPI: `POST /records`, `GET /runs`, `GET /runs/{run}`, `/steps`, `/gpu`, websocket `/live` |
| `flatline/collector/replay.py` | Merge a run's rank files, sort by time, send in 1-second batches at any speed |
| `flatline/cli.py` | `flatline collector`, `flatline replay`, `flatline stats` |

## Flow
```
monitor (each rank) --POST every 1 s--> collector --> SQLite
                                            └──> /live websocket --> dashboard
recording (rank*.jsonl) --replay--> collector or SQLite directly
```

## Choices
| Choice | Why |
|---|---|
| Monitor sets the collector with `FLATLINE_COLLECTOR` | No change to train.py's arguments |
| JSONL files stay the source of truth | A crashed collector loses nothing; replay rebuilds the database |
| Steps use INSERT OR REPLACE | Re-sent or replayed steps never duplicate |
| Replay sorts by (time, rank, type, step) | Same order every time, so the same recording gives the same result |
| `--as NEW_RUN_ID` on replay | Replay next to the original to compare them |
