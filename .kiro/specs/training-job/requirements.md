# Requirements: Training job (Step 1)

## Introduction

The training job is the "patient" Flatline watches. It must do the same work every step so a healthy GPU's step times stay flat and a slow GPU stands out.

## Requirements

### Requirement 1: Same work every step
**User story:** As the Flatline detector, I want every step to do identical work, so that any change in step time comes from the GPU, not the job.

**Acceptance criteria**
1. THE SYSTEM SHALL train a fixed-size model on fixed fake data with a fixed batch size per GPU.
2. THE SYSTEM SHALL use the same starting weights on every rank, from `--seed`.
3. WHEN run on 2 healthy T4 GPUs for 500 steps, THE SYSTEM SHALL keep the middle half of step times within 10% of the median.

### Requirement 2: Runs anywhere Flatline runs
**User story:** As a developer, I want one script for Kaggle, Modal and CPU workers.

**Acceptance criteria**
1. WHEN CUDA is available, THE SYSTEM SHALL use DDP with NCCL, 1 process per GPU.
2. WHEN CUDA is not available, THE SYSTEM SHALL use DDP with gloo on CPU with smaller default sizes.
3. THE SYSTEM SHALL be launched with `torchrun`.

### Requirement 3: Hooks for the monitor
**User story:** As the Step 2 monitor, I want fixed hook points so I can time each step without changing the loop.

**Acceptance criteria**
1. THE SYSTEM SHALL call `step_start`, `forward_done`, `backward_done` and `beat` once per step, in that order.
2. UNTIL Step 2 is built, THE SYSTEM SHALL use a no-op monitor.

### Requirement 4: Checkpoints for the fix
**User story:** As the Step 10 fix, I want to restart from the last saved state.

**Acceptance criteria**
1. THE SYSTEM SHALL save a checkpoint every `--ckpt-every` steps and at the last step, from rank 0 only.
2. THE SYSTEM SHALL write checkpoints atomically so a crash never leaves a broken file.
3. WHEN `--resume` is passed and a checkpoint exists, THE SYSTEM SHALL continue from its step.

### Requirement 5: Flatness report
**Acceptance criteria**
1. WHEN training ends, THE SYSTEM SHALL print each rank's median step time and spread, leaving out the first `--warmup` steps.
2. THE SYSTEM SHALL only judge flatness on GPUs, since CPU timing is noisy.
