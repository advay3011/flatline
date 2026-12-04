# Flatline

**A heart monitor for AI training.** Flatline catches the 1 slow GPU holding up a multi-GPU training job and shows the clues for why, using real hospital heart-monitoring tools on GPU data.

A personal project, built with Kiro. Work in progress: Steps 1 to 5 are built and tested on real GPUs. Step 6 (the detector) is built, real-GPU test next.

## The problem

When AI models train on many GPUs, every GPU must finish each step before any can move on. If 1 GPU slows down (it's shared with another job, it's power throttling, its CPU is busy, its sync is slow), every other GPU sits and waits. Nothing crashes, so nobody notices, and the job just burns money. Big companies built in-house tools for this. Small teams training on a few rented GPUs usually find slow GPUs by hand.

## The idea: hospital tools on GPUs

Hospitals solved "watch many heartbeats and catch the one going wrong" decades ago. Flatline treats **every training step as a heartbeat** and **every GPU as a patient**:

| Hospital tool | What Flatline does with it |
|---|---|
| **PhysioNet WFDB** (heart recording format) | Saves every run as a real WFDB record: 1 heart signal per GPU, annotations for fault start/end and alarms |
| **NeuroKit2** (heart-rate variability) | Computes SDNN and RMSSD (choppiness) on each GPU's step times, rescaled to human heartbeat range |
| **Ectopic beat correction** | Cleans out 1-off hiccups before computing heart stats, like HRV software does with odd heartbeats |
| **NEWS2** (UK hospital early warning score) | Scores 5 GPU vital signs 0 to 3 each and applies the hospital alert rules |

## What's built and working (Steps 1 to 6)

| Part | What it does | Status |
|---|---|---|
| Training job (`examples/train.py`) | Small PyTorch DDP job with steady work per step | ✓ Real 2x T4 runs |
| Monitor (`flatline/monitor/`) | CUDA-event step timing + GPU stats every second (pynvml), never blocks training | ✓ |
| Collector (`flatline/collector/`) | FastAPI + SQLite, live websocket, replay of any recording | ✓ Replay matches live exactly |
| Fault injector (`flatline/faults/`) | 5 faults on purpose + answer key: slow GPU, contention, overheat/power throttle, busy CPU, slow network | ✓ All 5 land on real GPUs |
| Medical layer (`flatline/medical/`) | WFDB + NeuroKit2 + NEWS2 scoring, GPU vs GPU | ✓ All 5 faults caught on the right GPU |
| Detector (`flatline/detect/`) | Hold, stand-out and all-slow-together rules + 3 comparison detectors | Built, not yet tested on real GPUs |

**Not built yet (honest scope):** AI diagnosis agent, dashboard, approve-to-restart fix, hosted demo, tuned evaluation. See `RESULTS.md` for what the numbers do and don't show.

## Try it (Kaggle, free GPUs)

Notebook with Accelerator = GPU T4 x2, Internet on:

```
!git clone https://github.com/advay3011/flatline.git
%cd flatline
!pip install -q -e .
!torchrun --nproc_per_node=2 examples/train.py --steps 500 --run-id demo --fault contention --fault-start 150 --fault-steps 200
!python checks/step4_check.py --run-id demo   # did the fault land?
!python checks/step5_check.py --run-id demo   # heart stats + NEWS2, writes a WFDB heart file
!python checks/step6_check.py --run-id demo   # all 4 detectors side by side
```

Faults: `--fault slow | contention | overheat | cpu | network | none`.

## Related work

Flatline is not the first straggler detector. NVIDIA's NVRx flags slow ranks from kernel timings; Google Cloud and Alibaba (Falcon, SysOM-AI) built in-house which-and-why systems; NVIDIA NVSentinel handles GPU health on Kubernetes. Flatline's angle: which GPU + the clues for why in 1 `pip install` for small teams, and hospital heart-rhythm stats for uneven slowdowns. Our same-work test idea follows Falcon's benchmark approach.

## Built with Kiro

`.kiro/steering/` holds the product, tech and guardrail rules. `.kiro/specs/` holds a requirements/design/tasks spec for every part built: training-job, monitor, collector, faults, medical, detector. Property-based tests (Hypothesis) check the rules in the specs.

## License

MIT
