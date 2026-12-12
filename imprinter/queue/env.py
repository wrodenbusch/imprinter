"""The job environment: thread caps and device pinning. Which devices a job may use, and how many
run at once, is the machine file's (imprinter.machine).
"""
from __future__ import annotations

THREAD_ENV = {"OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8", "OMP_WAIT_POLICY": "PASSIVE"}


def job_env(device: int, base: dict | None = None, kind: str | None = None) -> dict:
    """The environment of a launched job: the thread caps (PyTorch otherwise spawns a spinning
    worker per core per run) and, on an accelerator, its one device. That means
    CUDA_VISIBLE_DEVICES (and HIP_VISIBLE_DEVICES on ROCm) with PCI ordering, so a device index
    means the same device to the machine file, the job and nvidia-smi."""
    import os
    from imprinter import machine
    kind = kind or machine.device_kind()
    env = dict(os.environ if base is None else base, **THREAD_ENV)
    if kind == "cuda":
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(device))
        if machine.rocm():
            env["HIP_VISIBLE_DEVICES"] = str(device)
    return env


def job(name: str, cmd: str, out_dir: str) -> dict:
    """A runqueue job record (runqueue.py docstring: name, cmd, log, out)."""
    return {"name": name, "cmd": cmd, "log": f"{out_dir}/stdout.log", "out": out_dir}
