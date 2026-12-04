# Requirements: Medical layer (Step 5)

## Introduction

Reads each GPU's step times like a heart monitor (PhysioNet WFDB + NeuroKit2) and scores every GPU with the NEWS2 hospital early warning structure. This is the Frankenstein part.

## Requirements

### Requirement 1: Heart recordings
1. THE SYSTEM SHALL save every run as a WFDB record: 1 signal per GPU (its own work per step, ms) plus the whole step.
2. THE SYSTEM SHALL write annotations for fault start, fault end (from the answer key) and each alarm.
3. A WFDB record written and read back SHALL give the same step times.

### Requirement 2: Heart stats
1. THE SYSTEM SHALL treat each step as 1 heartbeat and each GPU's own work (forward time) as its beat interval.
2. THE SYSTEM SHALL rescale intervals so the median beat is 0.8 s, run NeuroKit2's HRV time functions, and convert back to real ms.
3. NeuroKit2's RMSSD SHALL match our own RMSSD within 1%.

### Requirement 3: 5 signals, GPU vs GPU
1. THE SYSTEM SHALL score, per GPU, over its last 20 steps: lag, RMSSD %, clock drop vs peers, busy drop vs peers, wait share caused.
2. Every signal SHALL compare a GPU to its peers, because healthy T4s already hit their power cap.
3. Scaling every step time by the same factor SHALL never change which GPU scores worst.

### Requirement 4: NEWS2 rules
1. THE SYSTEM SHALL score each signal 0 to 3 from the band table, add them up, and call 0-4 low, 5-6 medium, 7+ high.
2. Any single signal at 3 SHALL count as an alert even when the total is low.
3. The total SHALL never go down when a signal gets worse.

### Requirement 5: Flatline without rhythm stats
1. WITH `rhythm=False`, THE SYSTEM SHALL use the exact same signals and rules with RMSSD removed.
