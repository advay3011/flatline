"""The fault plan: which GPU gets sick, with what, when, for how long. Plus the answer key."""

import json
import os
import random
from dataclasses import asdict, dataclass

KINDS = ("slow", "contention", "overheat", "cpu", "network")
SLOW_SEVERITIES = (0.15, 0.30, 0.50)


@dataclass
class FaultPlan:
    kind: str = "none"
    rank: int = 0
    start_step: int = 0      # first sick step (1-based, like the monitor's step numbers)
    steps: int = 0           # how many steps it lasts
    severity: float = 0.0    # extra time as a share of a normal step (slow, network)
    seed: int | None = None

    @property
    def end_step(self):      # last sick step
        return self.start_step + self.steps - 1

    def active(self, step):
        return self.kind != "none" and self.start_step <= step <= self.end_step


def make_schedule(seed, world, total_steps, kinds=KINDS, warmup=60):
    """Random but repeatable: the same seed always gives the same plan."""
    rng = random.Random(seed)
    kind = rng.choice(list(kinds))
    start = rng.randint(warmup + 50, max(warmup + 51, int(total_steps * 0.4)))
    length = int(total_steps * rng.uniform(0.25, 0.45))
    length = max(20, min(length, total_steps - start))
    severity = rng.choice(SLOW_SEVERITIES) if kind in ("slow", "network") else 0.0
    return FaultPlan(kind, rng.randrange(world), start, length, severity, seed)


def write_labels(path, plan, run_id, world, total_steps, extra=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    label = dict(asdict(plan), end_step=plan.end_step if plan.kind != "none" else None,
                 run=run_id, world=world, total_steps=total_steps, **(extra or {}))
    with open(path, "w") as f:
        json.dump(label, f, indent=2)
    return label


def read_labels(path):
    with open(path) as f:
        return json.load(f)
