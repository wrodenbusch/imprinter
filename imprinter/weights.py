"""Weights-only exports of a run's selected checkpoint: ``model.safetensors`` (tensors, no pickle;
the spec in its header metadata) and ``config.json`` (the spec, step, arm id and backbone).
Readable with safetensors alone; rebuilt into a model by imprinter (``model.build``) without
unpickling anything. Loading still runs the backbone and injection code the spec names (a
``file:`` component pinned by sha256, a module from an installed distribution): no unpickling,
not no code. The pickled ``ckpt*.pt`` files stay on this machine: loading them runs code
(weights_only=False), so they are never shared.

The checkpoint exported is the one best-validation selection picks (``stats.paired``: lowest
``val_nats_tok`` after step 0, earliest on a tie): ``ckpt_best.pt`` under
``keep_checkpoints='best'``, ``ckpt_<step>.pt`` under ``'all'``. A content-addressed corpus with
a source travels without this machine's paths (they are not part of its identity), so the
exported spec has the same arm id and no local path. A spec naming ``file:`` components needs
those components (IMPRINTER_COMPONENTS) to rebuild its model. Standard library at module level."""
from __future__ import annotations

import json
import os
from typing import Any

FORMAT = "imprinter-weights-1"


def selected_checkpoint(run_dir: str) -> tuple[str, int]:
    """(file name, step) of the checkpoint best-validation selection picks for this run."""
    from imprinter.stats.paired import read_arm_selected
    log = os.path.join(run_dir, "train.jsonl")
    if not os.path.exists(log):
        raise FileNotFoundError(f"{run_dir}: no train.jsonl; not a run directory")
    # The score's own reader: one source of truth for which milestone validation selects.
    got = read_arm_selected({0: run_dir}, "val_nats_tok", select="val_nats_tok")
    if 0 not in got:
        raise ValueError(f"{run_dir}: no validation milestone after step 0; nothing to export")
    step = got[0].selected_step
    for name in ("ckpt_best.pt", f"ckpt_{step}.pt"):
        if os.path.exists(os.path.join(run_dir, name)):
            return name, step
    raise FileNotFoundError(f"{run_dir}: best validation is at step {step}, but neither "
                            f"ckpt_best.pt nor ckpt_{step}.pt exists")


def _portable(spec: Any) -> Any:
    import dataclasses
    c = spec.corpus
    if c.files and c.source:
        return dataclasses.replace(spec, corpus=dataclasses.replace(c, pack="", structure=""))
    return spec


def export_weights(run_dir: str, out_dir: str) -> dict:
    import torch
    from safetensors.torch import save_model
    from imprinter import resolve
    from imprinter.model import build
    from imprinter.resolve import file_sha256
    from imprinter.spec import Spec
    if os.path.exists(out_dir) and os.listdir(out_dir):
        raise FileExistsError(f"{out_dir}: the output directory must be absent or empty")
    name, step = selected_checkpoint(run_dir)
    ck = torch.load(os.path.join(run_dir, name), map_location="cpu", weights_only=False)  # our own file
    spec = Spec.from_json(ck["spec"])
    if ck.get("iter_num") != step:
        raise ValueError(f"{run_dir}/{name} holds step {ck.get('iter_num')}, but best validation "
                         f"is at step {step}")
    m = build(spec)
    m.load_state_dict(ck["model"])
    shared = _portable(spec)
    if shared.arm_id() != spec.arm_id():
        raise ValueError(f"blanking the corpus paths moved arm {spec.arm_id()}: the content-hash "
                         "rule is broken")
    text = shared.to_json()
    os.makedirs(out_dir, exist_ok=True)
    st = os.path.join(out_dir, "model.safetensors")
    # save_model, not save_file: it drops the tied duplicate (lm_head.weight is wte.weight) and
    # load_model restores the tie.
    save_model(m, st, metadata={"format": FORMAT, "spec": text, "step": str(step),
                                "arm_id": spec.arm_id()})
    cfg = os.path.join(out_dir, "config.json")
    with open(cfg, "w") as f:
        json.dump({"format": FORMAT, "arm_id": spec.arm_id(), "step": step, "checkpoint": name,
                   "backbone": spec.backbone or resolve.DEFAULT_BACKBONE,
                   "spec": json.loads(text)}, f, indent=1)
    return {"safetensors": st, "config": cfg, "sha256": "sha256:" + file_sha256(st), "step": step,
            "checkpoint": name}


def load_weights(path: str) -> tuple[Any, Any]:
    from safetensors import safe_open
    from safetensors.torch import load_model
    from imprinter.model import build
    from imprinter.spec import Spec
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
    if meta.get("format") != FORMAT or "spec" not in meta:
        raise ValueError(f"{path}: not an imprinter weights file (format {meta.get('format')!r})")
    spec = Spec.from_json(meta["spec"])
    if spec.arm_id() != meta.get("arm_id"):
        raise ValueError(f"{path}: the spec hashes to arm {spec.arm_id()}, the file says "
                         f"{meta.get('arm_id')}; written by an imprinter whose ids differ")
    m = build(spec)
    load_model(m, path)
    return spec, m
