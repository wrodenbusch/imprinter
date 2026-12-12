"""``imprint train <spec.json> --seed S --out DIR``: one run. The shape is train.py's loop
(topos-release/train.py:382-483) with these changes:

  * the model is ``model.build(spec)``: the spec's backbone (default the bundled nanoGPT) around
    its imprint; there is no ``model_args`` dict (train.py:236-241);
  * the loader is ``ImprintedPack.for_spec(spec)``; there is no sidecar derivation
    (train.py:162-184);
  * the checkpoint stores the spec JSON; resume rebuilds from it (train.py:251-276);
  * ``train.jsonl`` keeps the topos record shape (step, val_nats_tok, val_nats_page, lr,
    elapsed_s at milestones; step, loss, lr, dt_ms otherwise: train.py:350, 473) so
    stats/paired.py reads both projects' logs;
  * the header line of the log records the ``ImprintReport`` (plane and parameter costs) and
    the ASSUMED_LR flag, so the scorer can disclose them without re-opening the spec.

Deliberate differences from topos's train.py:

  1. The run stops right after the eval at ``max_iters``. topos takes one more optimizer
     update after its last eval, which logs nothing that is scored.
  2. Resume restores the batch generator's exact state from the checkpoint. topos replays
     ``iter_num * gradient_accumulation_steps`` draws of ``batch_size``, which is the wrong
     count under bucket batching (train.py:298-306).
  3. The checkpoint holds the spec, not ``model_args``.

``val_acc`` (and the test split when ``eval_test_records``) is logged at every milestone;
``keep_checkpoints='best'`` keeps only the best-validation model; the resumable ``ckpt.pt``
  is written during the run and deleted when it completes, since it exists only to restart
  an interrupted one.
The header names the family that *queued* the run, plus the imprinter commit/tree/dirty, the
device kind ("auto" picks cuda, then mps, then cpu: imprinter.machine), the precision it trained
in (bf16 where supported, else fp16 with a GradScaler on cuda, else fp32), the backbone, GPU and
CUDA. A run reused by a later family (Task 18's reuse) keeps its first family's id; the ledger
says which families reused it.
With ``eval_test_records=0`` no ``test_*`` key is written and no checkpoint carries a test number.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
import time

from imprinter.spec import Schedule, Spec


def get_lr(it: int, s: Schedule) -> float:
    """Linear warmup then cosine to min_lr (topos-release/train.py get_lr, minus lr_restart_at)."""
    if it < s.warmup_iters:
        return s.learning_rate * (it + 1) / (s.warmup_iters + 1)
    if it > s.lr_decay_iters:
        return s.min_lr
    r = (it - s.warmup_iters) / (s.lr_decay_iters - s.warmup_iters)
    return s.min_lr + 0.5 * (1.0 + math.cos(math.pi * r)) * (s.learning_rate - s.min_lr)


def _logged(log_path: str, key: str):
    """``key`` from the header line of an existing train.jsonl, or None."""
    try:
        with open(log_path) as f:
            return (json.loads(f.readline() or "{}").get("header") or {}).get(key)
    except (OSError, json.JSONDecodeError):
        return None


def train(spec: Spec, *, seed: int, out_dir: str, device: str = "auto", resume: bool = False,
          max_iters_guard: int | None = None, stop_after: int | None = None,
          log_interval: int = 20, family_id: str | None = None,
          campaign: str | None = None, ledger_path: str | None = None) -> int:
    import torch
    from contextlib import nullcontext

    from imprinter.model import build as build_model
    from imprinter.pack import ImprintedPack

    s = spec.schedule
    if max_iters_guard is not None and max_iters_guard != s.max_iters:
        raise SystemExit(f"--max_iters {max_iters_guard} != the spec's {s.max_iters}")
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    # ``IMPRINTER_DETERMINISTIC=1``: reproducible given the seed. OPT-IN, because switching it on
    # by default would change the conditions of every comparison already in flight, and some ops
    # have no deterministic implementation and raise rather than fall back.
    #
    # **It buys nothing measurable here, and the reason it was added was wrong.** Recorded because
    # the hypothesis was plausible, expensive to hold, and is now closed.
    #
    # The hypothesis: a paired contrast trains an arm and its baseline at the SAME seed so the only
    # difference between them is the coordinate, and non-deterministic kernels would break that --
    # the pair diverging for reasons unrelated to the imprint, so the measured spread would be
    # kernel noise rather than seed-to-seed variation in the effect. The robot corpus looked like a
    # textbook case: paired spread near 0.035 nats to step 4,000, roughly doubling by 12,000, and a
    # contrast's sign flipping between consecutive milestones.
    #
    # The measurement (runs/determinism, eight 2,000-step runs on one card): the baseline and the
    # arm each reproduce **bit-identically** at a fixed seed with this flag OFF, and the flag
    # changes no digit. The branch below was confirmed to execute. So the kernels were already
    # deterministic, and the large paired spread is GENUINE seed-to-seed variation in how much the
    # coordinate helps -- trajectories that diverge by seed, with the coordinate paying off on some
    # and not others. That is a property of the task, not a defect to fix.
    #
    # What survives: shorter runs really do have a smaller paired spread, so screening short and
    # confirming long is still right; and more seeds really is the only lever on the robot corpus,
    # unwelcome as that is. What does NOT survive: any claim that this project's multi-seed numbers
    # were measuring kernel noise. They were not. The flag stays because reproducibility is worth
    # having on its own terms, not because it fixes anything.
    if os.environ.get("IMPRINTER_DETERMINISTIC") == "1":
        # CUBLAS_WORKSPACE_CONFIG must be set in the environment BEFORE CUDA initialises, so the
        # caller sets it; warn here rather than failing, since the rest still helps.
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
            print("imprinter: IMPRINTER_DETERMINISTIC=1 without CUBLAS_WORKSPACE_CONFIG set to"
                  " :4096:8 -- cuBLAS matmuls may still be non-deterministic", file=sys.stderr)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    from imprinter import machine, resolve
    device_type = machine.device_kind(device.split(":")[0])
    dev = torch.device(device if ":" in device else device_type)
    prec = machine.precision(device_type, dev if device_type == "cuda" else None)
    if prec == "bf16":
        ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    elif prec == "fp16":
        ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    else:
        ctx = nullcontext()
    if device_type == "cuda":
        from torch.nn.attention import SDPBackend, sdpa_kernel
        kernels = [SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION,
                   SDPBackend.EFFICIENT_ATTENTION]                  # train.py:150-155
        if prec == "fp32":
            # No half-precision fused path to rely on: allow the math kernel as the fallback.
            # Only here, so the bf16/fp16 kernel choice (and milestone 1's numbers) is unchanged.
            kernels.append(SDPBackend.MATH)
        sdpa_kernel(kernels).__enter__()
    #: A pass-through unless fp16: scale() returns the loss unchanged and step() is optimizer.step(),
    #: so bf16 and fp32 runs are bit-identical to before.
    scaler = torch.amp.GradScaler("cuda", enabled=prec == "fp16")

    pack = ImprintedPack.for_spec(spec)
    gen = torch.Generator().manual_seed(seed)
    model = build_model(spec).to(dev)
    optimizer = model.configure_optimizers(s.weight_decay, s.learning_rate, s.betas, device_type)
    iter_num, best = 0, 1e9
    log_path = os.path.join(out_dir, "train.jsonl")
    if resume:
        ck = torch.load(os.path.join(out_dir, "ckpt.pt"), map_location=dev, weights_only=False)
        if ck["spec"] != spec.to_json():
            raise SystemExit(f"checkpoint in {out_dir} is a different arm")
        was = ck.get("precision") or _logged(log_path, "precision")
        if was is not None and was != prec:
            raise SystemExit(f"checkpoint in {out_dir} trained in {was}; this device would resume "
                             f"it in {prec}. Resume on a device with the same precision, or start "
                             "a new run")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        iter_num, best = ck["iter_num"], ck["best_val_loss"]
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        gen.set_state(ck["gen_state"].cpu())   # map_location=dev moved it; Generator.set_state wants CPU
    else:
        pack.prime(gen)
    run = torch.compile(model) if s.compile else model

    def log(rec: dict) -> None:
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    if not os.path.exists(log_path) or os.path.getsize(log_path) == 0:
        from imprinter.share import source_identity
        gpu = torch.cuda.get_device_name(dev) if device_type == "cuda" else None
        log({"header": {"arm_id": spec.arm_id(), "name": spec.name, "seed": seed,
                        "family_id": family_id, "campaign": campaign,
                        "imprinter": source_identity(), "gpu": gpu, "cuda": torch.version.cuda,
                        "device": device_type, "precision": prec,
                        "backbone": spec.backbone or resolve.DEFAULT_BACKBONE,
                        "imprint": dataclasses.asdict(model.imprint.report()),
                        "assumed_lr": not s.lr_smoked, "torch": torch.__version__}})

    def save(obj: dict, name: str) -> None:
        """Write beside, then rename: an interrupted write never destroys the previous file."""
        path = os.path.join(out_dir, name)
        torch.save(obj, path + ".tmp")
        os.replace(path + ".tmp", path)

    classify = spec.task == "classify"

    def _extra(C, L) -> dict:
        """The arguments a backbone only needs when the corpus or the task calls for them.

        **An existing backbone on an existing corpus must see exactly the call it saw before.**
        ``cont`` and ``lengths`` are threaded in only when there is something to thread: a
        discrete corpus has no vectors and a language model finds its own mask in ``y != -1``.
        Passing them unconditionally broke every outside backbone whose ``forward`` did not
        already accept them -- a contract change for third-party code, in exchange for nothing.
        A backbone that wants continuous positions or classification accepts the arguments; one
        that does not is untouched.
        """
        kw = {}
        if C is not None:
            kw["cont"] = C
        if classify:
            kw["lengths"] = L
        return kw

    @torch.no_grad()
    def evaluate(split: str, n: int) -> dict[str, float]:
        """The milestone metrics for this task, keyed as the statistics layer reads them.

        A contrast names whichever metric it wants (``stats.family.Contrast.metric``) and the
        scorer reads that key out of the log, so a new task needs no change anywhere in the
        statistics: it only has to write its numbers under ``<split>_`` names.

        **The classifier logs ERROR, not accuracy.** Every predicate, selection rule and floor in
        this project assumes lower is better -- ``at="best"`` means the arm's lowest value of the
        metric, and a hypothesis reads ``mean(...) < 0``. Logging error rate keeps that true, so
        a classification family is scored by exactly the machinery a language-modelling family
        is. Accuracy is logged too, because it is what a benchmark quotes, but nothing selects
        on it.
        """
        run.eval()
        tot, n_tok, n_rec, hit = 0.0, 0, 0, 0
        for ix in pack.eval_batches(split, n):
            X, Y, P, C, L = pack.get_batch_records(ix, dev)
            with ctx:
                logits, loss = run(X, Y, pos=P, **_extra(C, L))
            if classify:
                nt = len(ix)
                hit += int((logits.argmax(-1) == Y).sum())
            else:
                m = Y != -1
                nt = int(m.sum())
                hit += int((logits.argmax(-1)[m] == Y[m]).sum())
            tot += float(loss) * nt
            n_tok += nt
            n_rec += len(ix)
        run.train()
        if classify:
            acc = hit / n_rec
            return {"cls_nats": tot / n_rec, "cls_err": 1.0 - acc, "cls_acc": acc}
        return {"nats_tok": tot / n_tok, "nats_page": tot / n_rec, "acc": hit / n_tok}

    # **An arm with nothing to train must still run.** ``loss.backward()`` raises
    # "element 0 of tensors does not require grad" when no parameter requires one, and that is a
    # real configuration rather than a mistake: a frozen backbone carrying a FIXED coordinate
    # trains literally nothing, which is exactly what makes a frozen result interpretable
    # instead of an adapter in disguise. A round-four campaign lost 4.5 declared GPU-hours to
    # this crash and had to fake a trainable scalar multiplied by zero to get around it.
    # The forward pass, the evaluation and the logging are all still wanted; only the gradient
    # machinery is skipped.
    trains = any(p.requires_grad for p in model.parameters())
    if not trains:
        print("imprinter: no parameter requires a gradient, so this arm trains nothing; "
              "running the forward and evaluation passes only", file=sys.stderr)
    t_start = t0 = time.time()
    while True:
        lr = get_lr(iter_num, s)
        for g in optimizer.param_groups:
            g["lr"] = lr
        if iter_num % s.eval_interval == 0 or iter_num == s.max_iters:
            vm = evaluate("val", s.eval_records)
            rec = dict(step=iter_num, lr=lr, **{f"val_{k}": v for k, v in vm.items()})
            # The quantity checkpoints and "best" are chosen by: validation loss for a language
            # model, validation ERROR for a classifier. Both are lower-is-better, which is what
            # lets one selection rule serve both.
            v_sel = vm["cls_err"] if classify else vm["nats_tok"]
            if s.eval_test_records:
                # scored and logged, never used to choose anything (morphe paired_select.py)
                tm = evaluate("test", s.eval_test_records)
                rec.update({f"test_{k}": v for k, v in tm.items()})
            rec["elapsed_s"] = time.time() - t_start
            log(rec)
            if iter_num > 0:
                improved = v_sel < best
                best = min(best, v_sel)
                # ``val_selected`` is the quantity "best" was chosen by, whatever the task.
                # The task's own metric is written beside it under its established name -- a
                # language-modelling checkpoint keeps ``val_nats_tok`` exactly as before, because
                # the dashboard, the agent API and the provenance tests all read that key and a
                # rename would have broken every one of them for no gain.
                sel = dict(val_selected=v_sel,
                           **({"val_cls_err": v_sel} if classify
                              else {"val_nats_tok": v_sel}))
                if s.keep_checkpoints == "all":
                    save(dict(model=model.state_dict(), spec=spec.to_json(), iter_num=iter_num,
                                    **sel), f"ckpt_{iter_num}.pt")
                elif improved:
                    save(dict(model=model.state_dict(), spec=spec.to_json(), iter_num=iter_num,
                                    **sel,
                                    test_nats_tok=rec.get("test_nats_tok"),
                                    test_cls_err=rec.get("test_cls_err")), "ckpt_best.pt")
                full = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                            spec=spec.to_json(), iter_num=iter_num, best_val_loss=best,
                            gen_state=gen.get_state(), precision=prec)
                if scaler.is_enabled():
                    full["scaler"] = scaler.state_dict()
                save(full, "ckpt.pt")
        if iter_num >= s.max_iters or (stop_after is not None and iter_num >= stop_after):
            break
        groups, step_tokens = pack.step_batches("train", s.records_per_step, s.token_budget,
                                                generator=gen)
        if classify:
            # The denominator has to match the numerator below: records, not tokens. The record
            # draw and the bucketing are untouched, so a classify arm and a read arm at the same
            # seed see the identical records in the identical order.
            step_tokens = sum(len(g) for g in groups)
        step_loss = 0.0
        for grp in groups:
            X, Y, P, C, L = pack.get_batch_records(grp, dev)
            # A classifier's loss is per RECORD, so the grouping-neutral weight counts records,
            # not tokens: weighting a classification loss by token count would make a long
            # record's label matter more than a short one's, which is not the benchmark's metric.
            n_tok = len(grp) if classify else int((Y != -1).sum())
            with ctx:
                _, loss = run(X, Y, pos=P, **_extra(C, L))
                loss = loss * (n_tok / step_tokens)   # token-weighted: grouping-neutral (train.py)
            step_loss += loss.item()
            if trains:
                scaler.scale(loss).backward()
        if trains:
            if s.grad_clip:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), s.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        t1 = time.time()
        if iter_num % log_interval == 0:
            log(dict(step=iter_num, loss=step_loss, lr=lr, dt_ms=(t1 - t0) * 1000))
        t0 = t1
        iter_num += 1
    if iter_num >= s.max_iters and s.keep_checkpoints == "best":
        # The run finished, so its RESUME checkpoint is dead weight. ckpt.pt exists only to
        # restart an interrupted run and carries optimiser state, which makes it about three
        # times the size of ckpt_best.pt (341 MB against 118 MB on average here). Nothing ever
        # deleted it, so 2,647 of them had accumulated across closed rounds: 904 GB, against 312
        # GB for every best checkpoint in the project combined. `keep_checkpoints="best"` says
        # plainly that only the best model is wanted; this is that promise kept.
        #
        # Only on a real completion -- never on a `--stop_after` smoke, which may legitimately be
        # resumed -- and only when a best checkpoint exists to keep, so a run that somehow saved
        # no best is left with its resume state rather than nothing.
        ck, best_ck = os.path.join(out_dir, "ckpt.pt"), os.path.join(out_dir, "ckpt_best.pt")
        if stop_after is None and os.path.exists(best_ck) and os.path.exists(ck):
            os.remove(ck)
    if ledger_path and iter_num >= s.max_iters:
        # The run is over: record the hash of its log in the ledger now, before anyone reads it.
        # Done here, not in the queue, because only train knows the run finished at max_iters
        # (not a smoke --stop_after) and the queue is generic and knows nothing of the ledger.
        # Tamper-evidence only: a later edit of train.jsonl no longer matches this line.
        import hashlib
        from imprinter.stats.family import Ledger, LedgerEntry
        with open(log_path, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        Ledger(ledger_path).append(LedgerEntry(
            family_id or "", campaign or "", "run_finished", time.time(), "", 0, 0, None,
            integrity={"key": f"{spec.arm_id()}/s{seed}", "sha256": sha}))
    # Return the step actually reached, so a caller can verify completion without re-reading the
    # log. The CLI's positive completion check used to open train.jsonl itself, which meant a
    # caller that stubbed this function -- as the job-command test does, legitimately, to check
    # CLI dispatch rather than training -- hit a missing log and was failed by a check that had
    # nothing to verify. Reporting the step moves the fact to the only place that knows it, and a
    # stub that reports nothing is exempt because nothing ran.
    return int(iter_num)
