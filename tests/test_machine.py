"""The machine file: defaults with no file, this box's rules reproduced from a file, refusal of
unknown or malformed keys, device choice by torch, and precision by device."""
import pytest

from imprinter import machine

BOX = ('devices = [3, 4, 5, 6]\nmax_concurrent = 4\nexclude = [7]\n'
       'foreign_process_check = true\n')


def write(tmp_path, text):
    p = tmp_path / "machine.toml"
    p.write_text(text)
    return str(p)


def test_no_file_means_every_visible_device(tmp_path, monkeypatch):
    monkeypatch.delenv("IMPRINTER_MACHINE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    m = machine.load()
    assert (m.devices, m.max_concurrent, m.exclude, m.foreign_process_check) == (None, None, frozenset(), False)
    monkeypatch.setattr(machine.Machine, "visible", lambda self, kind=None: [0, 1])
    assert m.usable("cuda") == [0, 1] and m.cap("cuda") == 2
    assert m.is_free(1, "cuda") and not m.is_free(2, "cuda")


def test_this_box_rules_come_from_its_file(tmp_path, monkeypatch):
    monkeypatch.setattr(machine.Machine, "visible", lambda self, kind=None: list(range(8)))
    m = machine.load(write(tmp_path, BOX))
    assert m.usable("cuda") == [3, 4, 5, 6] and m.cap("cuda") == 4 and m.exclude == {7}
    assert not m.is_free(7, "cuda") and not m.is_free(2, "cuda")
    calls = []

    def smi(argv, **kw):
        calls.append(argv)
        import subprocess
        return subprocess.CompletedProcess(argv, 0, "GPU-x, 4242\n" if argv[-1] == "4" else "", "")
    monkeypatch.setattr(machine, "rocm", lambda: False)
    monkeypatch.setattr(machine, "_nvidia", lambda: True)
    monkeypatch.setattr(machine.subprocess, "run", smi)
    assert m.is_free(3, "cuda") and not m.is_free(4, "cuda")       # 4 runs a process we did not start
    assert all(a[0] == "nvidia-smi" for a in calls)
    off = machine.load(write(tmp_path, BOX.replace("true", "false")))
    calls.clear()
    assert off.is_free(4, "cuda") and calls == []                    # no probe when it is off


def test_the_named_file_must_exist_and_be_well_formed(tmp_path, monkeypatch):
    monkeypatch.setenv("IMPRINTER_MACHINE", str(tmp_path / "absent.toml"))
    with pytest.raises(FileNotFoundError):
        machine.load()
    for bad in ('gpus = [1]\n', 'devices = "some"\n', 'max_concurrent = 0\n', 'exclude = 7\n',
                'foreign_process_check = "yes"\n'):
        with pytest.raises(ValueError):
            machine.load(write(tmp_path, bad))


def test_device_choice_and_precision(monkeypatch):
    have = {"cuda": False, "mps": True, "cpu": True}
    monkeypatch.setattr(machine, "available", lambda k: have[k])
    assert machine.device_kind() == "mps" and machine.device_kind("cpu") == "cpu"
    with pytest.raises(machine.DeviceUnavailable):
        machine.device_kind("cuda")
    have["cuda"] = True
    assert machine.device_kind() == "cuda"
    import torch
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)
    assert machine.precision("cuda") == "bf16"
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: False)
    assert machine.precision("cuda") == "fp16"
    assert machine.precision("mps") == machine.precision("cpu") == "fp32"
    # bf16 only by emulation is not bf16: the device must run it natively.
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: including_emulation)
    assert machine.precision("cuda") == "fp16"


def _restricted_parent(monkeypatch, value, count):
    import torch
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", value)
    monkeypatch.setattr(machine, "rocm", lambda: False)
    monkeypatch.setattr(machine, "_nvidia", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: count)


def test_a_restricted_parent_pins_jobs_to_its_own_entries(tmp_path, monkeypatch):
    """Under CUDA_VISIBLE_DEVICES=5,6 torch sees devices 0 and 1; jobs must get 5 and 6."""
    from imprinter.queue.env import job_env
    _restricted_parent(monkeypatch, "5,6", 2)
    m = machine.load(write(tmp_path, ""))
    assert m.visible("cuda") == m.usable("cuda") == [5, 6] and m.cap("cuda") == 2
    assert [job_env(d, base={}, kind="cuda")["CUDA_VISIBLE_DEVICES"] for d in m.usable("cuda")] == ["5", "6"]
    assert m.is_free(5, "cuda") and not m.is_free(0, "cuda")
    _restricted_parent(monkeypatch, "7", 1)
    assert machine.load(write(tmp_path, "exclude = [7]\n")).usable("cuda") == []
    _restricted_parent(monkeypatch, "GPU-aaaa,GPU-bbbb", 2)                  # UUIDs pass through
    assert job_env(machine.load(write(tmp_path, "")).usable("cuda")[1], base={}, kind="cuda")[
        "CUDA_VISIBLE_DEVICES"] == "GPU-bbbb"


def test_uuids_compare_by_index_where_nvidia_smi_can_say(tmp_path, monkeypatch):
    import subprocess
    _restricted_parent(monkeypatch, "GPU-aaaa,GPU-bbbb", 2)
    monkeypatch.setattr(machine, "_nvidia", lambda: True)
    monkeypatch.setattr(machine.subprocess, "run", lambda argv, **k: subprocess.CompletedProcess(
        argv, 0, "0, GPU-aaaa\n1, GPU-bbbb\n" if "--query-gpu=index,uuid" in argv else "", ""))
    m = machine.load(write(tmp_path, "exclude = [1]\nforeign_process_check = true\n"))
    assert m.usable("cuda") == ["GPU-aaaa"] and m.is_free("GPU-aaaa", "cuda")


def test_the_queue_launches_on_the_parents_entries(tmp_path, monkeypatch):
    """runqueue end to end (Popen faked): a parent restricted to 5,6 launches its jobs there."""
    import json
    import sys
    from imprinter.queue import runqueue
    _restricted_parent(monkeypatch, "5,6", 2)
    monkeypatch.setenv("IMPRINTER_MACHINE", write(tmp_path, ""))
    monkeypatch.setattr(machine, "available", lambda k: k in ("cuda", "cpu"))
    jobs = tmp_path / "jobs.json"
    jobs.write_text(json.dumps([{"name": f"j{i}", "cmd": "true", "log": str(tmp_path / f"j{i}.log")}
                                for i in range(2)]))
    seen = []

    class Done:
        pid = 1

        def __init__(self, cmd, env, **_):
            seen.append(env["CUDA_VISIBLE_DEVICES"])

        def poll(self):
            return 0
    monkeypatch.setattr(runqueue.subprocess, "Popen", Done)
    monkeypatch.setattr(sys, "argv", ["runqueue", str(jobs), "--device", "cuda", "--poll", "0"])
    runqueue.main()
    assert seen == ["5", "6"]


def test_a_cpu_queue_neither_waits_on_gpus_nor_probes(tmp_path, monkeypatch):
    import json
    import sys
    from imprinter.queue import runqueue
    monkeypatch.setenv("IMPRINTER_MACHINE", write(tmp_path, BOX))
    monkeypatch.setattr(machine.subprocess, "run", lambda *a, **k: 1 / 0)    # no nvidia-smi
    monkeypatch.setattr(machine.Machine, "visible", lambda self, kind=None: 1 / 0)
    jobs = tmp_path / "jobs.json"
    jobs.write_text(json.dumps([{"name": f"j{i}", "cmd": "true", "log": str(tmp_path / f"j{i}.log")}
                                for i in range(3)]))
    started = []

    class Done:
        pid = 1

        def __init__(self, cmd, env, **_):
            started.append("CUDA_VISIBLE_DEVICES" in env)

        def poll(self):
            return 0
    monkeypatch.setattr(runqueue.subprocess, "Popen", Done)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(sys, "argv", ["runqueue", str(jobs), "--device", "cpu", "--poll", "0"])
    runqueue.main()
    assert started == [False, False, False]          # all three ran at once, none pinned


def test_job_env_pins_one_device_only_on_an_accelerator(monkeypatch):
    from imprinter.queue.env import job_env
    monkeypatch.setattr(machine, "rocm", lambda: True)
    e = job_env(4, base={"PATH": "/x"}, kind="cuda")
    assert (e["CUDA_VISIBLE_DEVICES"], e["HIP_VISIBLE_DEVICES"], e["CUDA_DEVICE_ORDER"]) == ("4", "4", "PCI_BUS_ID")
    c = job_env(0, base={"PATH": "/x"}, kind="cpu")
    assert "CUDA_VISIBLE_DEVICES" not in c and c["OMP_NUM_THREADS"] == "8" and c["PATH"] == "/x"


@pytest.mark.gpu
def test_fp16_trains_where_bf16_is_unsupported(tmp_path, monkeypatch):
    import json, torch
    from imprinter.verbs.train import train
    from tests.refs import make_synthetic, seq_coord, synth_spec
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: False)
    from imprinter.verbs.build import build
    spec = synth_spec(make_synthetic(tmp_path), seq_coord())
    assert not [f for f in build(spec) if f.level == "error"]
    out = tmp_path / "run"
    train(spec, seed=0, out_dir=str(out), device="cuda")
    lines = [json.loads(l) for l in open(out / "train.jsonl")]
    assert lines[0]["header"]["precision"] == "fp16"
    assert all(l.get("loss", 0) == l.get("loss", 0) for l in lines[1:])        # no NaN


def test_jobs_per_device_and_our_own_processes(tmp_path, monkeypatch):
    """jobs_per_device lets the queue share a card among its own jobs; a process descended from
    the queue is ours, anything else on the card is still foreign."""
    monkeypatch.setattr(machine.Machine, "visible", lambda self, kind=None: list(range(8)))
    m = machine.load(write(tmp_path, BOX + "jobs_per_device = 3\n"))
    assert m.jobs_per_device == 3
    assert machine.load(write(tmp_path, BOX)).jobs_per_device == 1          # the default
    with pytest.raises(ValueError, match="jobs_per_device"):
        machine.load(write(tmp_path, BOX + "jobs_per_device = 0\n"))

    def smi(argv, **kw):
        import subprocess
        return subprocess.CompletedProcess(argv, 0, "GPU-x, 111\nGPU-x, 222\n" if argv[-1] == "4" else "", "")
    monkeypatch.setattr(machine, "rocm", lambda: False)
    monkeypatch.setattr(machine, "_nvidia", lambda: True)
    monkeypatch.setattr(machine.subprocess, "run", smi)
    parents = {111: 50, 50: 10, 222: 60, 60: 1}                              # 111 descends from 10
    monkeypatch.setattr(machine, "_ppid", lambda pid: parents.get(pid, 0))
    assert not m.is_free(4, "cuda")                                          # foreign by default
    assert not m.is_free(4, "cuda", ours=10)                                 # 222 is someone else's
    parents[60] = 10                                                         # now both are ours
    assert m.is_free(4, "cuda", ours=10)


def test_free_slots_spread_jobs_and_respect_foreign_cards():
    from imprinter.queue.runqueue import free_slots

    class M:
        jobs_per_device = 3

        def is_free(self, c, kind, ours=None):
            return c != 5                                # card 5 runs someone else's process
    slots = free_slots([3, 4, 5, 6], [3, 3, 4], M(), "cuda", 1)
    assert slots == [6, 4, 6, 3, 4, 6]                   # every card's next slot in turn; never 5
    M.jobs_per_device = 1
    assert free_slots([3, 4, 5, 6], [3], M(), "cuda", 1) == [4, 6]   # one per card, as before


def test_an_excluded_card_cannot_hide_behind_an_unmappable_uuid(tmp_path, monkeypatch):
    """The parent names devices by UUID, the file excludes by index, and nvidia-smi is absent,
    so the two cannot be compared. The excluded card must not quietly stay usable."""
    monkeypatch.setattr(machine.Machine, "visible",
                        lambda self, kind=None: ["GPU-aaaa", "GPU-bbbb"])
    monkeypatch.setattr(machine, "_smi_gpus", lambda: None)          # nvidia-smi unavailable
    m = machine.load(write(tmp_path, 'devices = "all"\nexclude = [7]\n'))
    assert m.usable("cuda") == []                 # cannot prove either is not card 7
    free = machine.load(write(tmp_path, 'devices = "all"\n'))        # nothing excluded by index
    assert free.usable("cuda") == ["GPU-aaaa", "GPU-bbbb"]
    monkeypatch.setattr(machine, "_smi_gpus", lambda: [(0, "GPU-aaaa"), (7, "GPU-bbbb")])
    mapped = machine.load(write(tmp_path, 'devices = "all"\nexclude = [7]\n'))
    assert mapped.usable("cuda") == ["GPU-aaaa"]  # with the mapping, 7 is excluded properly
