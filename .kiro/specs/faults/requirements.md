# Requirements: Fault injector (Step 4)

## Introduction

Makes 1 GPU sick on purpose and writes the answer key, so every detector can be graded against the truth.

## Requirements

### Requirement 1: The 5 faults
1. **Slow GPU:** WHEN active, THE SYSTEM SHALL make the target GPU spin for `severity × normal step time` each step (15%, 30% or 50%).
2. **Contention:** WHEN active, THE SYSTEM SHALL run a second program on the target GPU that holds ~3 GB and works in uneven bursts.
3. **Overheat:** WHEN active, THE SYSTEM SHALL run nonstop heavy math with little memory on the target GPU until it hits its heat or power limit.
4. **Busy CPU:** THE SYSTEM SHALL give each local rank its own CPU cores, and WHEN active, SHALL max out the target rank's cores.
5. **Slow network:** WHEN active, THE SYSTEM SHALL hold back the target rank's gradient sync once per step through a DDP communication hook.

### Requirement 2: Plans and answer key
1. THE SYSTEM SHALL take the fault, target GPU, start, length and severity from flags, OR pick them at random from `--fault-seed`.
2. THE SYSTEM SHALL give the same plan for the same seed.
3. THE SYSTEM SHALL write `runs/<run-id>/labels.json` with the true answer before training starts.
4. ON CPU, a seeded plan SHALL only pick faults that work without a GPU (slow, cpu, network).

### Requirement 3: Clean up
1. WHEN the fault window ends or training exits, THE SYSTEM SHALL stop every background program it started.

### Requirement 4: Measurable
1. The slow GPU fault SHALL land within 5% of its setting (measured by `checks/step4_check.py`).
