# Requirements: Detector (Step 6)

## Introduction

Decides when it's really time to sound the alarm, using the medical layer's NEWS2 scores, and provides the 3 detectors Flatline is graded against.

## Requirements

### Requirement 1: Alarm rules
1. THE SYSTEM SHALL raise no alerts in the first 50 steps.
2. THE SYSTEM SHALL alert only WHEN a GPU's NEWS2 says alert for 5 scored steps in a row (hold).
3. THE SYSTEM SHALL alert only WHEN that GPU's NEWS2 total beats every other GPU's by 3+ points (stand out).
4. IF every GPU looks sick at once, THEN THE SYSTEM SHALL NOT raise a slow-GPU alert (all slow together).
5. THE SYSTEM SHALL raise 1 alert per episode, and a new one only after the GPU looks healthy again.

### Requirement 2: Alert content
1. Each alert SHALL name the GPU, how much slower it is over its last 5 steps, how long it's been sick, how long the other GPUs wait per step, and an estimated cost at a configurable GPU price.

### Requirement 3: Hospital-style hiccup cleanup
1. BEFORE computing heart stats, THE SYSTEM SHALL replace up to 15% of a window's steps that sit far from the window's typical step (ectopic beat correction), and keep them when more steps jump around (real choppiness).

### Requirement 4: Comparison detectors
1. Hang watchdog: alert only when a GPU sends no step for 30 s.
2. Tuned threshold: alert when a GPU's median own work is over X times its peers' for K steps in a row (step times only).
3. Flatline without rhythm stats: the same code with 1 flag, RMSSD removed.

### Requirement 5: Fair timing
1. THE SYSTEM SHALL measure time-to-catch from the step the sick GPU actually started slowing (true onset), not when the fault program was launched.
