"""``imprint decode``: free-running greedy recovery. The model generates each token from its own
previous choices, with the structure supplied (FROM_SOURCE); recovery is the fraction of tokens
that match. morphe's paper (§5) found its gain did not survive this: teacher-forced 23.8% vs
free-running 16.3%, below a 16.9% lookup table. Run for the confirmation family's finalists."""
from __future__ import annotations

import json
import os
import statistics as st

from imprinter.spec import InferenceMode, Spec


def _decodable(spec: Spec) -> None:
    for c in spec.coordinates:
        r = c.at_inference
        if not (r.mode is InferenceMode.FROM_SOURCE
                or (r.mode is InferenceMode.FROM_PREFIX and r.parser == "identity")):
            raise ValueError(f"{c.name}: greedy decoding needs every coordinate supplied by the "
                             f"source or the sequence index; {r.mode.value} ({r.parser}) would "
                             "have to be recomputed from generated tokens")


def greedy_recovery(spec: Spec | None, run_dir: str, *, split: str = "test", device: str = "auto",
                    limit: int | None = None) -> dict:
    """``spec`` None: the spec the run's checkpoint was trained on (a confirmation run retrains a
    search spec under the campaign's schedule, so its spec file differs). The test split is
    decoded only for a run whose own schedule evaluated it: a test-blind run stays test-blind,
    whatever campaign the caller names."""
    if spec is not None:
        _decodable(spec)                                # refused before anything is loaded
    import torch
    from imprinter.weights import selected_checkpoint
    name, step = selected_checkpoint(run_dir)            # the step validation selects
    ck_path = os.path.join(run_dir, name)
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)  # our own file
    trained = Spec.from_json(ck["spec"])
    if spec is None:
        spec = trained
        _decodable(spec)
    if ck["spec"] != spec.to_json():
        raise ValueError(f"the checkpoint in {run_dir} is a different arm")
    if split == "test" and not trained.schedule.eval_test_records:
        raise ValueError(f"{run_dir} was trained test-blind (eval_test_records=0); its test split "
                         "is not decoded")
    if ck.get("iter_num") != step:
        raise ValueError(f"{ck_path} holds step {ck.get('iter_num')}, but best validation is at "
                         f"step {step}")
    _decodable(spec)
    from imprinter import machine
    from imprinter.model import build as build_model
    from imprinter.pack import ImprintedPack
    kind = machine.device_kind(device.split(":")[0])
    device = device if ":" in device else kind
    dev = torch.device(device)
    model = build_model(spec).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    pack = ImprintedPack.for_spec(spec)
    lo, hi = pack.splits[split]
    recs = list(range(lo, hi if limit is None else min(hi, lo + limit)))
    recs.sort(key=lambda r: int(pack.tok_off[r + 1]) - int(pack.tok_off[r]))
    size = spec.schedule.micro_batch
    per, agree, first = [], 0, 0
    slicing = None
    with torch.no_grad():
        for i in range(0, len(recs), size):
            X, Y, P, C, L = pack.get_batch_records(recs[i:i + size], dev)
            B, T = X.shape
            # Only when the corpus has vectors; a discrete backbone sees the
            # call it always saw. `decode` is language-modelling only.
            _kw = {} if C is None else {"cont": C}
            tf_logits, _ = model(X, Y, pos=P, **_kw)                 # teacher-forced, for the self-check
            gen = X.clone()
            preds = torch.empty(B, T, dtype=torch.long, device=dev)
            for j in range(T):
                logits, _ = model(gen[:, :j + 1],
                                  pos={n: v[:, :j + 1] for n, v in P.items()},
                                  **({} if C is None else {"cont": C[:, :j + 1]}))
                preds[:, j] = logits[:, -1].argmax(-1)
                if j + 1 < T:
                    gen[:, j + 1] = preds[:, j]
            agree += int((preds[:, 0] == tf_logits[:, 0].argmax(-1)).sum())
            first += B
            if slicing is None:
                # The self-check: the same loop fed the true prefix must reproduce teacher
                # forcing at every position, or the slicing is wrong.
                m0 = Y != -1
                same = torch.zeros(B, T, dtype=torch.bool, device=dev)
                for j in range(T):
                    lg, _ = model(X[:, :j + 1], pos={n: v[:, :j + 1] for n, v in P.items()})
                    same[:, j] = lg[:, -1].argmax(-1) == tf_logits[:, j].argmax(-1)
                slicing = float(same[m0].float().mean())
            m = Y != -1
            for b in range(B):
                per.append(float((preds[b][m[b]] == Y[b][m[b]]).float().mean()))
    out = {"split": split, "records": len(per), "mean": st.mean(per), "median": st.median(per),
           "first_step_agreement": agree / first, "slicing_agreement": slicing,
           "checkpoint": os.path.basename(ck_path),
           "step": step}
    with open(os.path.join(run_dir, f"decode_{split}.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out
