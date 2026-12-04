# Devpost submission text (paste into the form)

## Tagline
A heart monitor for AI training: real hospital heart software that catches the 1 slow GPU holding up the whole job.

## Inspiration
When an AI model trains on many GPUs, every GPU waits for the slowest one at every step. A GPU that's shared with another job, power throttling, or starved by a busy CPU quietly slows the whole job down. Nothing crashes, so nobody notices, and the job burns money. Big companies built in-house tools to find these "stragglers." Small teams on a few rented GPUs mostly find them by hand. Hospitals solved "watch many heartbeats and catch the one going wrong" decades ago, so I stitched their tools onto GPUs.

## What it does
Flatline treats every training step as a heartbeat and every GPU as a patient.
- A monitor inside PyTorch DDP times every step on every GPU (CUDA events) and reads GPU vital signs every second (temperature, clock, power, busy %, memory, slowdown reasons)
- A collector stores it all (FastAPI + SQLite), streams it live, and replays any run
- A medical layer saves each run as a real **PhysioNet WFDB** heart recording, computes heart-rate variability with **NeuroKit2** (RMSSD = how choppy a GPU's steps are), cleans out 1-off hiccups with **ectopic beat correction**, and scores 5 GPU vital signs with the **NEWS2** hospital early warning rules
- A detector decides when to alarm (the GPU must stay sick, must stand out from its peers, and it's not an alarm if every GPU slows together), compared against a hang watchdog, a simple threshold detector, and Flatline without rhythm stats
- A fault injector makes 1 GPU sick on purpose (slow GPU, contention, overheat/power throttle, busy CPU, slow network) and writes the answer key, so every detector can be graded

## How I built it
PyTorch DDP on Kaggle's 2x Tesla T4, pynvml, FastAPI, SQLite, wfdb, NeuroKit2, pytest + Hypothesis. Planned and organized in Kiro with steering files and 1 spec per part.

## Results (real 2x T4 runs, single development runs)
- Healthy steps are flat: 142 ms median, 2.2% spread
- All 5 faults land on real GPUs: slow GPU 26% (set 30%), contention 139%, overheat/power throttle 114%, busy CPU 7%, slow network 14% slower
- The medical layer scored the right GPU highest in all 5 faults. Contention made the sick GPU's choppiness (RMSSD) jump to 56% vs ~3.5% healthy
- Every run is saved as a WFDB file that real heart software can open
- Honest limits: these are single dev runs, not a tuned evaluation; false alarms still need tuning; the AI diagnosis agent, dashboard and fix aren't built yet

## Challenges
- Kaggle hides which programs run on a GPU, so contention is proven by GPU memory that isn't ours (679 MB normal → 4,029 MB)
- Healthy T4s already hit their power cap, so every signal compares a GPU to its neighbor, never to its spec sheet
- The busy-CPU fault did nothing at first (training barely uses the CPU), so I added realistic data loading
- RMSSD reacts to 1-step hiccups; the fix came straight from hospitals: ectopic beat correction
- Bedrock access was blocked on a brand-new AWS account, so the AI diagnosis step is still to come

## What's next
Tune the detector to 1 false alarm per hour on separate tuning runs, run the full with/without-rhythm evaluation, add the Strands-on-Bedrock diagnosis agent with code-verified evidence, a dashboard, and approve-to-restart.

## Built with Kiro (write-up)
- **Steering** (`.kiro/steering/`): product.md (what Flatline is and the plain-English alert voice), tech.md (stack and rules like "the monitor never blocks training"), guardrails.md (no invented numbers, "the evidence points to" wording, never claim no other tool detects stragglers)
- **Specs** (`.kiro/specs/`): a requirements/design/tasks spec for each part built: training-job, monitor, collector, faults, medical, detector. Requirements in EARS form; tasks track real results from GPU runs
- **Property-based tests**: Hypothesis checks rules from the specs (NeuroKit2's RMSSD matches our own math within 1%, the NEWS2 total never drops when a signal gets worse, rescaling never changes which GPU looks worst, all GPUs slowing together never alarms, same recording gives the same result)

> **Before you paste this section:** only keep what's true about how YOU used Kiro. If Kiro wrote or ran specific parts, say which. Don't claim hooks or MCP, since they weren't built.

## Related work
NVIDIA NVRx flags slow ranks; Google Cloud and Alibaba (Falcon, SysOM-AI) built in-house which-and-why systems; NVIDIA NVSentinel handles GPU health on Kubernetes. Flatline's angle is small teams and hospital heart-rhythm stats.

---

# Video script (under 3 minutes, screen recording)

1. **0:00 to 0:20 · The problem.** Show the README. "When AI trains on many GPUs, every GPU waits for the slowest one. 1 slow GPU, nothing crashes, the whole job burns money."
2. **0:20 to 0:45 · The stitch.** "Hospitals already watch many heartbeats and catch the one going wrong. Flatline treats every training step as a heartbeat and every GPU as a patient, using real heart software: WFDB, NeuroKit2 and the NEWS2 hospital score."
3. **0:45 to 1:45 · Live on Kaggle.** Show a contention run on 2 T4s, then `step4_check` (sick GPU's own work 16 → 63 ms, extra memory 679 → 4,029 MB), then `step5_check` (choppiness 56% vs 3.5%, NEWS2 alert on GPU 1, WFDB file written).
4. **1:45 to 2:20 · All 5 faults.** Show RESULTS.md: all 5 land, the right GPU scores highest every time.
5. **2:20 to 2:45 · Kiro + honesty.** Flash `.kiro/steering` and `.kiro/specs`. "Next: tune false alarms, the Bedrock diagnosis agent, and a dashboard."
6. **2:45 to 3:00 · Close.** "Flatline: hospitals catch the 1 heartbeat going wrong. Now so can your GPUs."
