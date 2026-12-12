"""Per-machine compute policy, read from a file rather than written in code: which accelerator
devices the harness may use, how many jobs run at once, which devices to leave alone, and whether
to probe for other users' processes. The file is ``$IMPRINTER_MACHINE`` if set, else
``~/.config/imprinter/machine.toml``. With no file, the policy is every visible device, as many
jobs at once as there are devices, nothing excluded and no probe.

    # An example machine file: an 8-GPU box shared with another project.
    devices = [3, 4, 5, 6]          # or "all"
    max_concurrent = 4
    exclude = [7]                   # e.g. card 7, which the owner keeps out of use
    foreign_process_check = true    # a GPU running a process we did not start is not free

The device kind is torch's: "cuda" (ROCm builds report as cuda too), then "mps", then "cpu".
A device id is what the driver takes in CUDA_VISIBLE_DEVICES: a physical index, in PCI order
(``queue.env.job_env`` sets CUDA_DEVICE_ORDER so a job, the machine file and nvidia-smi agree),
or a UUID. When the parent process is itself restricted (CUDA_VISIBLE_DEVICES, or on ROCm
HIP_/ROCR_VISIBLE_DEVICES), the visible devices are that list's own entries and a job is pinned
to one of them verbatim, never to torch's renumbered index. The file's ``devices`` and
``exclude`` are compared with them by index, a UUID mapping to its index where nvidia-smi can
say. Standard library at module level; torch is imported inside functions."""
from __future__ import annotations

import os
import subprocess
import tomllib
from dataclasses import dataclass

KEYS = frozenset({"devices", "max_concurrent", "exclude", "foreign_process_check",
                  "jobs_per_device"})
KINDS = ("auto", "cuda", "mps", "cpu")


class DeviceUnavailable(RuntimeError):
    """No device of the requested kind on this machine."""


def machine_path() -> str:
    return os.environ.get("IMPRINTER_MACHINE") or os.path.expanduser("~/.config/imprinter/machine.toml")


def available(kind: str) -> bool:
    import torch
    if kind == "cuda":
        return torch.cuda.is_available()
    if kind == "mps":
        mps = getattr(torch.backends, "mps", None)
        return bool(mps) and mps.is_available()
    return kind == "cpu"


def rocm() -> bool:
    import torch
    return getattr(torch.version, "hip", None) is not None


def _nvidia() -> bool:
    import torch
    return torch.version.cuda is not None and not rocm()


def device_kind(requested: str = "auto") -> str:
    """The torch device type to run on. "auto": cuda, else mps, else cpu. A named kind that is not
    available here raises DeviceUnavailable rather than silently running somewhere else."""
    if requested not in KINDS:
        raise ValueError(f"device {requested!r}: expected one of {list(KINDS)}")
    if requested == "auto":
        return next(k for k in ("cuda", "mps", "cpu") if available(k))
    if not available(requested):
        raise DeviceUnavailable(f"no {requested} device on this machine")
    return requested


def precision(kind: str, device=None) -> str:
    """Training precision on a device type: "bf16" where the device itself runs bf16 (torch's
    report without emulation, asked of ``device`` when given), else "fp16" (autocast plus a
    GradScaler) on cuda; "fp32" on mps and cpu. With ``device`` None nothing initialises CUDA:
    the question goes to whatever device is current."""
    if kind != "cuda":
        return "fp32"
    import torch
    from contextlib import nullcontext
    with (torch.cuda.device(device) if device is not None else nullcontext()):
        return "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16"


def _entry(x):
    """A device id as the driver takes it: an index (int) or a UUID-like string."""
    s = str(x).strip()
    return int(s) if s.isdigit() else s


def visible_env(kind: str = "cuda") -> list | None:
    """The parent's own device restriction, as the entries it lists (CUDA_VISIBLE_DEVICES; on
    ROCm first HIP_VISIBLE_DEVICES, then ROCR_VISIBLE_DEVICES), or None when nothing restricts
    it. Like the driver, the list stops at the first empty or negative entry."""
    if kind != "cuda":
        return None
    names = (("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES") if rocm() else ()) + ("CUDA_VISIBLE_DEVICES",)
    for n in names:
        v = os.environ.get(n)
        if v is None:
            continue
        out = []
        for e in v.split(","):
            e = e.strip()
            if not e or e.startswith("-"):
                break
            out.append(_entry(e))
        return out
    return None


def _smi_gpus() -> list[tuple[int, str]] | None:
    """(index, uuid) of every NVIDIA GPU, in nvidia-smi's (PCI) order, or None without it."""
    if not _nvidia():
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    rows = []
    for line in out.stdout.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit():
            rows.append((int(parts[0]), parts[1]))
    return rows


def _key(entry, gpus=None):
    """What two device ids are compared by: a UUID (or a unique UUID prefix, as the driver
    accepts) maps to its physical index when nvidia-smi can say; anything else is itself."""
    if isinstance(entry, int) or not gpus:
        return entry
    hit = [i for i, u in gpus if u == entry or u.startswith(entry)]
    return hit[0] if len(hit) == 1 else entry


@dataclass(frozen=True)
class Machine:
    devices: tuple | None = None                    # None: every visible device
    max_concurrent: int | None = None               # None: one job per usable device
    exclude: frozenset = frozenset()
    foreign_process_check: bool = False
    source: str = "default (no machine file)"
    #: How many of the queue's own jobs may share one device (a small model leaves most of a
    #: card idle). Jobs never share a device with a process the queue did not start.
    jobs_per_device: int = 1

    def visible(self, kind: str | None = None) -> list:
        """Device ids a job may be pinned to, in the parent's own terms: the entries of the
        parent's CUDA_VISIBLE_DEVICES (or ROCm's equivalents) when set, never torch's renumbered
        indices; otherwise the physical indices (nvidia-smi's, else torch's count). On mps and
        cpu there is one device, 0."""
        kind = kind or device_kind()
        if kind != "cuda":
            return [0]
        import torch
        env = visible_env(kind)
        if env is not None:
            return env[:torch.cuda.device_count()]
        rows = _smi_gpus()
        return [i for i, _ in rows] if rows else list(range(torch.cuda.device_count()))

    def _gpus(self, *ids):
        return _smi_gpus() if any(isinstance(x, str) for x in ids) else None

    def _unmappable(self, vis, gpus) -> list:
        """Visible entries that are UUIDs this machine cannot map to an index, while the file
        names devices or exclusions by index. Without nvidia-smi the two cannot be compared, so
        an excluded card would silently stay usable; such an entry is dropped instead."""
        by_index = [x for x in (*(self.devices or ()), *self.exclude) if isinstance(x, int)]
        if not by_index:
            return []
        return [v for v in vis if isinstance(v, str) and _key(v, gpus) == v]

    def usable(self, kind: str | None = None) -> list:
        """The visible devices the file allows and does not exclude, as the parent names them
        (so ``job_env`` writes back exactly that entry). Always [0] on mps and cpu."""
        kind = kind or device_kind()
        if kind != "cuda":
            return [0]
        vis = self.visible(kind)
        gpus = self._gpus(*vis, *(self.devices or ()), *self.exclude)
        ex = {_key(x, gpus) for x in self.exclude}
        want = None if self.devices is None else {_key(d, gpus) for d in self.devices}
        drop = set(map(str, self._unmappable(vis, gpus)))
        return [v for v in vis if str(v) not in drop and _key(v, gpus) not in ex
                and (want is None or _key(v, gpus) in want)]

    def cap(self, kind: str | None = None) -> int:
        if self.max_concurrent is not None:
            return self.max_concurrent
        kind = kind or device_kind()
        if kind != "cuda":
            return 1
        return max(1, len(self.usable(kind)))

    def is_free(self, device, kind: str | None = None, ours: int | None = None) -> bool:
        """On cuda: False for a device the file does not allow (or that is not visible). With
        ``foreign_process_check`` on NVIDIA, also False when nvidia-smi lists a compute process on
        it that is not ours -- descended from process ``ours`` (the queue), or any process at
        all when ``ours`` is None -- or when nvidia-smi cannot be run. On mps and cpu always
        True: there is no device to share."""
        kind = kind or device_kind()
        if kind != "cuda":
            return True
        usable = self.usable(kind)
        gpus = self._gpus(device, *usable)
        if _key(_entry(device), gpus) not in {_key(u, gpus) for u in usable}:
            return False
        if not (self.foreign_process_check and _nvidia()):
            return True
        try:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                  "--format=csv,noheader", "-i", str(device)],
                                 capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return False
        if out.returncode != 0:
            return False
        pids = [int(r.split(",")[-1]) for r in out.stdout.strip().splitlines() if r.strip()]
        return all(ours is not None and _descends(p, ours) for p in pids)


def _ppid(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return int(f.read().rsplit(")", 1)[1].split()[1])
    except (OSError, ValueError, IndexError):
        return 0


def _descends(pid: int, root: int) -> bool:
    for _ in range(64):                       # a process tree is never this deep
        if pid == root:
            return True
        if pid <= 1:
            return False
        pid = _ppid(pid)
    return False


def load(path: str | None = None) -> Machine:
    named = path or os.environ.get("IMPRINTER_MACHINE")
    p = named or machine_path()
    if not os.path.exists(p):
        if named:
            raise FileNotFoundError(f"{p}: the machine file named here does not exist")
        return Machine()
    with open(p, "rb") as f:
        d = tomllib.load(f)
    unknown = set(d) - KEYS
    if unknown:
        raise ValueError(f"{p}: unknown keys {sorted(unknown)}; a machine file takes {sorted(KEYS)}")
    dev = d.get("devices", "all")
    if dev == "all":
        devices = None
    elif isinstance(dev, list) and all(_is_id(x) for x in dev):
        devices = tuple(_entry(x) for x in dev)
    else:
        raise ValueError(f'{p}: devices must be "all" or a list of device ids (indices or UUIDs), '
                         f'got {dev!r}')
    mc = d.get("max_concurrent")
    if mc is not None and (type(mc) is not int or mc < 1):
        raise ValueError(f"{p}: max_concurrent must be a positive integer, got {mc!r}")
    ex = d.get("exclude", [])
    if not (isinstance(ex, list) and all(_is_id(x) for x in ex)):
        raise ValueError(f"{p}: exclude must be a list of device ids (indices or UUIDs), got {ex!r}")
    fc = d.get("foreign_process_check", False)
    if type(fc) is not bool:
        raise ValueError(f"{p}: foreign_process_check must be true or false, got {fc!r}")
    jp = d.get("jobs_per_device", 1)
    if type(jp) is not int or jp < 1:
        raise ValueError(f"{p}: jobs_per_device must be a positive integer, got {jp!r}")
    return Machine(devices, mc, frozenset(_entry(x) for x in ex), fc, p, jp)


def _is_id(x) -> bool:
    return (type(x) is int and x >= 0) or (isinstance(x, str) and bool(x.strip())
                                           and not x.strip().startswith("-") and "," not in x)
