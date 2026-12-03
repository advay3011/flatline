# Flatline

A heart monitor for AI training. Flatline catches the 1 slow GPU holding up your training job, tells you why, and restarts without it when you approve.

Built for Kiroween 2026 (Frankenstein track) with Kiro.

> Work in progress. Results, demo link and video coming before Dec 4.

## Setup (Step 0)

### On your laptop

```bash
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch                    # CPU build is fine on a laptop
pip install -e ".[agent,dev]"
pip install modal && modal setup
aws configure
```

### Check 2 (NeuroKit2, runs on your laptop)

```bash
python checks/check2_neurokit.py
```

### Kaggle (GPU T4 x2, Internet On)

Paste each line into its own notebook cell:

```
!git clone https://github.com/<your-username>/flatline.git
%cd flatline
!pip install -q -e .
!nvidia-smi
!torchrun --nproc_per_node=2 checks/check3_ddp.py
!python checks/check1_gpu_stats.py --seconds 180
```

### Modal and Bedrock (from your laptop)

```bash
modal run checks/modal_test.py
python checks/bedrock_test.py --model-id <id from the Bedrock console> --region us-east-1
```

## License

MIT
