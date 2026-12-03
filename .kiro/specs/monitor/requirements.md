# Requirements: Monitor (Step 2)

## Introduction

The monitor takes each GPU's vital signs: how long every step took, and the GPU's stats every second. It must never slow training down.

## Requirements

### Requirement 1: Step timing
1. WHEN `beat()` is called, THE SYSTEM SHALL record the step number, total time, forward time, backward time and update time for that rank.
2. ON GPU, THE SYSTEM SHALL time forward, backward and update with CUDA events.
3. ON CPU, THE SYSTEM SHALL time them with a wall clock.

### Requirement 2: GPU vital signs every second
1. THE SYSTEM SHALL sample its own GPU once per second in a background thread: temperature, SM clock, max SM clock, power, power limit, utilization, slowdown reasons, process count.
2. THE SYSTEM SHALL record total GPU memory used (NVML) and our own memory (PyTorch reserved), so "extra memory that isn't ours" can prove contention. (Kaggle hides the process list, found in setup Check 1.)
3. THE SYSTEM SHALL record CPU load.
4. IF NVML is missing or a stat is unavailable, THEN THE SYSTEM SHALL record it as null and keep running.

### Requirement 3: Never block training
1. THE SYSTEM SHALL queue records without blocking and write them in a background thread every 1 second.
2. THE SYSTEM SHALL add less than 1% to median step time (500 steps with vs without `--no-monitor`).

### Requirement 4: Recordings
1. THE SYSTEM SHALL write 1 JSONL file per rank to `runs/<run-id>/rank<N>.jsonl`.
2. WHERE a collector URL is set, THE SYSTEM SHALL also POST each batch to it, and a failed POST SHALL never lose data.
