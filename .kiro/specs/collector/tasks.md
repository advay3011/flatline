# Tasks: Collector (Step 3)

- [x] 1. SQLite database with steps and gpu_stats tables
- [x] 2. FastAPI server: receive, store, read back, live websocket
- [x] 3. Replay at any speed, into the database or a running collector
- [x] 4. CLI: collector, replay, stats
- [x] 5. Tests: no duplicate steps, same replay twice gives same rows, API saves and streams
- [x] 6. CPU end-to-end: 2 workers send 400 steps live, replay gives identical steps
- [ ] 7. Kaggle: live run fills both tables, replay matches
