---
inclusion: always
---

# Guardrails (never break these)

1. The AI agent never acts. It can only read data through the MCP tools and suggest a fix.
2. Every number the agent cites is re-read from the database by plain code and marked VERIFIED or UNVERIFIED. A cause with no verified evidence is shown as "unknown".
3. Nothing restarts or changes a training job without an explicit human Approve. Every fix is logged: who, when, which GPU.
4. No invented numbers anywhere: alerts, UI, README, results. If it wasn't measured, it isn't shown.
5. Causes are worded "the evidence points to [cause]", never "proves".
6. The alarm tones are "inspired by IEC 60601-1-8". Never say "compliant with".
7. Never claim no other tool detects stragglers. NVIDIA's NVRx and others do. Flatline's claim is which + why + fix in 1 install for small teams, plus heart-rhythm stats for uneven slowdowns.
8. Detector settings are tuned only on the tuning set, never on test runs. Every detector is tuned to the same false alarm rate before scoring.
9. Full Flatline and "Flatline without rhythm stats" run through the same code, switched by 1 flag.
