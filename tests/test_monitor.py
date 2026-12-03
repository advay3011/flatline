import json

import torch

from flatline.monitor import Monitor
from flatline.monitor.nvml import decode_reasons


def test_reasons_decode():
    assert decode_reasons(0) == []
    assert decode_reasons(0x4 | 0x20) == ["power_cap", "thermal"]


def test_monitor_writes_steps_on_cpu(tmp_path):
    mon = Monitor("t", rank=0, local_rank=0, device=torch.device("cpu"), out_dir=str(tmp_path))
    for _ in range(5):
        mon.step_start(); mon.forward_done(); mon.backward_done(); mon.beat()
    mon.close()
    recs = [json.loads(line) for line in open(tmp_path / "t" / "rank0.jsonl")]
    steps = [r for r in recs if r["type"] == "step"]
    assert [r["step"] for r in steps] == [1, 2, 3, 4, 5]
    assert all(r["total_ms"] >= 0 and r["fwd_ms"] >= 0 for r in steps)
