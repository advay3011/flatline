# Requirements: Collector (Step 3)

## Introduction

The collector gathers what every GPU's monitor sends into 1 database, streams it live to the dashboard, and replays old recordings as if they were live.

## Requirements

### Requirement 1: Receive and store
1. THE SYSTEM SHALL accept batches of monitor records at `POST /records`.
2. THE SYSTEM SHALL store step records in a `steps` table and GPU readings in a `gpu_stats` table in 1 SQLite file.
3. IF the same step is received twice, THEN THE SYSTEM SHALL keep 1 copy.

### Requirement 2: Live stream
1. WHEN a batch arrives, THE SYSTEM SHALL push it to every client connected to the `/live` websocket.

### Requirement 3: Recording and replay
1. THE SYSTEM SHALL treat each run's monitor files (`runs/<run-id>/rank<N>.jsonl`) as its recording.
2. THE SYSTEM SHALL replay a recording into the database or a running collector at 1x, 10x or instant speed.
3. THE SYSTEM SHALL give the same records every time the same recording is replayed.

### Requirement 4: Read back
1. THE SYSTEM SHALL list runs and return a run's steps and GPU readings, filtered by "since" so the dashboard and agent can fetch only what's new.
