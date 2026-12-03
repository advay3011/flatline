"""Modal test: ask Modal for 1 GPU and print nvidia-smi.

From your laptop (after `pip install modal` and `modal setup`):
    modal run checks/modal_test.py
"""

import modal

app = modal.App("flatline-setup-check")


@app.function(gpu="T4", timeout=300)
def gpu_check():
    import subprocess

    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)


@app.local_entrypoint()
def main():
    gpu_check.remote()
    print("Modal works. You got a GPU in the cloud.")
