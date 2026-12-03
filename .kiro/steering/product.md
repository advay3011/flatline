---
inclusion: always
---

# Product: Flatline

Flatline is a heart monitor for AI training. It catches the 1 slow GPU holding up a multi-GPU training job, says why it's slow, and restarts the job without it when a human approves.

## Who it's for

Small and mid-size teams training on 2 to 64 GPUs who don't have a platform team or big-company tooling: startups renting GPUs, university labs, ML engineers on rented clusters.

## What it does

1. Watches every training step on every GPU (step times + GPU stats).
2. Finds which GPU is slow using hospital heart-monitoring methods: WFDB recordings, NeuroKit2 heart-rate variability (SDNN, RMSSD) and the NEWS2 early warning score.
3. Finds why with an AI agent (Strands on Amazon Bedrock) whose every claim is checked by plain code.
4. Fixes it only after a human taps Approve.

## The pitch

Other tools tell you a GPU is slow. Flatline tells you which one, why, and fixes it when you say so.

## Voice for alerts and UI text

- Plain English a non-expert can read. Short sentences.
- Name the GPU, how much slower it is, for how long, and the estimated cost.
- Causes are always worded "the evidence points to [cause]", never "proves" or "is caused by".
- Never invent a number. Every number shown must come from the database.

## Scope for the hackathon

Tested on 2 to 4 GPUs plus up to 64 CPU workers. No Kubernetes, no Slurm, no user accounts. The demo runs from recordings.
