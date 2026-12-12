"""``imprint`` command line: build | train | score | search | validate | ledger | export |
reproduce | lookup | fetch."""
from __future__ import annotations

import argparse
import json
import os
import sys
from os import environ as _ENV

from imprinter.spec import Spec


def _lookup_name(key, a) -> str:
    """Every parameter that changes the table is in the name, so runs never overwrite."""
    if a.bins is None:
        return f"{key}-int-a{a.alpha}.json"
    return f"{key}-b{a.bins}-lo{a.lo}-hi{a.hi}-a{a.alpha}.json"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="imprint", description=__doc__)
    sub = ap.add_subparsers(dest="verb", required=True)
    v = sub.add_parser("validate", help="static checks on a spec; exit 1 on any error")
    v.add_argument("spec")
    b = sub.add_parser("build", help="run extractors, cache coordinates, audit causality")
    b.add_argument("spec")
    t = sub.add_parser("train", help="one run of one arm at one seed")
    t.add_argument("spec"); t.add_argument("--seed", type=int, required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--init_from", choices=("scratch", "resume"), default="scratch",
                   help="runqueue appends --init_from=resume on a retry when ckpt.pt exists")
    t.add_argument("--max_iters", type=int, default=None,
                   help="must equal the spec's; lets runqueue know the expected final step")
    t.add_argument("--stop_after", type=int, default=None, help="smoke: stop after this step's eval")
    t.add_argument("--device", default="auto", help="auto (cuda, then mps, then cpu), cuda, cuda:N, mps or cpu")
    t.add_argument("--family", default=None)
    t.add_argument("--ledger", default=None, help="ledger to record the finished log's hash in")
    t.add_argument("--campaign-name", dest="campaign_name", default=None)
    t.add_argument("--components", default=None,
                   help="component root for file: references (the campaign directory)")
    s = sub.add_parser("score", help="score a declared family")
    s.add_argument("family_id"); s.add_argument("--partial", action="store_true")
    s.add_argument("--campaign", required=True)
    q = sub.add_parser("search", help="drive a proposer through propose/run/score")
    q.add_argument("proposer"); q.add_argument("--campaign", required=True)
    l = sub.add_parser("ledger", help="list every family proposed in a campaign")
    l.add_argument("--campaign", required=True)
    cp = sub.add_parser("pin-campaign", help="pin a campaign's terms in its run root, or report "
                                             "how the file now differs from the pin")
    cp.add_argument("--campaign", required=True)
    cp.add_argument("--overwrite", action="store_true",
                    help="re-pin deliberately changed terms (the operator's call, not an "
                         "agent's; the previous pin stays in campaign.pin.log)")
    x = sub.add_parser("export", help="one shareable JSON file for a finished family")
    x.add_argument("family_id"); x.add_argument("--campaign", required=True)
    lk = sub.add_parser("lookup", help="the no-model lookup baseline for one coordinate of a spec")
    lk.add_argument("spec"); lk.add_argument("--coordinate", required=True)
    lk.add_argument("--campaign", required=True)
    lk.add_argument("--bins", type=int, default=None)
    lk.add_argument("--lo", type=float, default=None); lk.add_argument("--hi", type=float, default=None)
    lk.add_argument("--alpha", type=float, default=0.5)
    lk.add_argument("--test", action="store_true",
                    help="also the test split: only for a campaign that evaluates test, and never "
                         "when an agent is running (IMPRINTER_AGENT set)")
    r = sub.add_parser("reproduce", help="check a shared file: code, data, builds, start, result")
    r.add_argument("file"); r.add_argument("--root", required=True)
    r.add_argument("--through", default="result", choices=("code", "data", "builds", "start", "result"))
    r.add_argument("--rescore", metavar="EARLIER.json", nargs="?", const="",
                   help="do not retrain: compare against the retrain already under --root, "
                        "carrying forward the code, data and builds stages EARLIER.json "
                        "recorded. For when the comparison changed and the runs did not")
    op = sub.add_parser("open", help="open a round: record its question and every fact the "
                                     "harness can resolve (refuses without a label and a "
                                     "question)")
    op.add_argument("--round", required=True, help="short id, e.g. r6-dna")
    op.add_argument("--label", default="", help="human label, e.g. 'Round 6 - codon phase'")
    op.add_argument("--question", default="", help="what the round is trying to find out, "
                                                   "written BEFORE it runs")
    op.add_argument("--campaign", action="append", default=[], metavar="CAMPAIGN_JSON",
                    help="repeatable: every campaign this round covers")
    op.add_argument("--guidance", action="append", default=[], metavar="PATH",
                    help="repeatable: program.md, IDEAS.md, anything the researcher was given")
    op.add_argument("--success", default="", help="what would count as an answer")
    op.add_argument("--novelty", default="",
                    help="what is new here against the published literature, naming the prior "
                         "art it is new against (a round may legitimately have none)")
    op.add_argument("--notes", default="")
    op.add_argument("--from", dest="from_file", default="",
                    help="JSON with any of the above keys; command-line flags win")
    op.add_argument("--rounds-root", default=None)
    op.add_argument("--repo", default="", help="repository whose HEAD is recorded (default cwd)")
    op.add_argument("--overwrite", action="store_true")
    op.set_defaults(fn=None)

    cl = sub.add_parser("close", help="close a round: did anything improve the model, by the "
                                      "confirmation standard (refuses without an explicit "
                                      "verdict and a conclusion)")
    cl.add_argument("--round", required=True)
    cl.add_argument("--from", dest="from_file", default="",
                    help="JSON with the researcher's judgement: improved, standard, headline, "
                         "predicate, refutations, conclusion, lessons")
    cl.add_argument("--improved", choices=["yes", "no"], default=None)
    cl.add_argument("--conclusion", default="")
    cl.add_argument("--nats", type=float, default=None,
                    help="the headline effect in nats; the perplexity percent is computed")
    cl.add_argument("--contrast", default="", help="which contrast the headline is")
    cl.add_argument("--predicate", default="", help="the pre-registered predicate, verbatim")
    cl.add_argument("--predicate-verdict", choices=["true", "false"], default=None)
    cl.add_argument("--standard", default="", help="what confirmation meant for this round")
    cl.add_argument("--lesson", action="append", default=[], metavar="TEXT")
    cl.add_argument("--refutation", action="append", default=[], metavar="TEXT")
    cl.add_argument("--notes", default="")
    cl.add_argument("--rounds-root", default=None)
    cl.add_argument("--repo", default="")
    cl.add_argument("--overwrite", action="store_true")
    cl.set_defaults(fn=None)

    db = sub.add_parser("dashboard", help="one HTML page of every campaign's results and what "
                        "is running now; discovers campaigns by itself")
    db.add_argument("--serve", type=int, metavar="PORT", default=None,
                    help="serve it, regenerating on each request (default: print to stdout)")
    db.add_argument("--out", help="write the page to a file instead")
    db.add_argument("--host", default="127.0.0.1")
    db.set_defaults(fn=None)
    fe = sub.add_parser("fetch", help="fetch and verify a content-addressed spec's data; print "
                        "the local pack directory")
    fe.add_argument("spec")
    fe.add_argument("--root", default=None,
                    help="where a built pack goes (default <IMPRINTER_CACHE>/data)")
    w = sub.add_parser("weights", help="export a run's best checkpoint as safetensors plus "
                       "config.json (weights only, no pickle)")
    w.add_argument("run"); w.add_argument("--out", required=True)
    pl = sub.add_parser("publish-library", help="a finished campaign as prior work for later "
                        "agents (validation figures only; read-only)")
    pl.add_argument("campaign"); pl.add_argument("--library", default=None)
    pl.add_argument("--replace", action="store_true")
    pb = sub.add_parser("publish", help="one family as a Hub dataset repo (private by default)")
    pb.add_argument("family_id"); pb.add_argument("--campaign", required=True)
    pb.add_argument("--repo", required=True, help="ORG/NAME of the dataset repo")
    pb.add_argument("--public", action="store_true", help="create the repo public (explicit opt-in)")
    pb.add_argument("--private", action="store_true", help="the default; accepted as a no-op")
    pb.add_argument("--dry-run", action="store_true", help="stage and print; no network at all")
    pb.add_argument("--checkpoints", action="store_true", help="include safetensors weights")
    pb.add_argument("--with-data", action="store_true", help="include the data (licence permitting)")
    pb.add_argument("--stage", default=None, help="staging directory (default: a new temp dir)")
    pb.add_argument("--yes", action="store_true", help="confirm a non-interactive push")
    dc = sub.add_parser("decode", help="free-running greedy recovery for one trained run")
    dc.add_argument("spec", nargs="?", default=None,
                    help="the arm's spec (default: the one the run's checkpoint was trained on)")
    dc.add_argument("--run", required=True)
    dc.add_argument("--split", default="test"); dc.add_argument("--device", default="auto")
    dc.add_argument("--limit", type=int, default=None); dc.add_argument("--campaign", required=True)
    pp = sub.add_parser("propose", help="validate, build and pre-register one family (JSON)")
    pp.add_argument("proposal"); pp.add_argument("--campaign", required=True)
    for verb, helptext in (("run", "queue an accepted family's missing runs (JSON)"),
                           ("status", "per-arm, per-seed state of a family (JSON)"),
                           ("results", "the scored family (JSON); refused until complete")):
        sp_ = sub.add_parser(verb, help=helptext)
        sp_.add_argument("family_id"); sp_.add_argument("--campaign", required=True)
        if verb == "results":
            sp_.add_argument("--partial", action="store_true")
        if verb == "run":
            sp_.add_argument("--wait", action="store_true", help="then block until it finishes")
            sp_.add_argument("--poll", type=float, default=60.0)
            sp_.add_argument("--timeout-h", type=float, default=None)
    wt = sub.add_parser("wait", help="block until a family is complete or failed (JSON); exit "
                        "0 complete, 1 failed, 2 timeout, 3 refused or errored")
    wt.add_argument("family_id"); wt.add_argument("--campaign", required=True)
    wt.add_argument("--poll", type=float, default=60.0)
    wt.add_argument("--timeout-h", type=float, default=None)
    spc = sub.add_parser("space", help="what may be proposed, budget left, runs done (JSON)")
    spc.add_argument("--campaign", required=True)
    a = ap.parse_args(argv)
    if _ENV.get("IMPRINTER_AGENT") and getattr(a, "campaign", None):
        from imprinter.campaign import Campaign
        try:
            closed = not Campaign.load(a.campaign).agent_readable
        except (OSError, ValueError, KeyError, TypeError):
            closed = False                    # the verb itself reports a bad campaign file
        if closed:
            print(json.dumps({"refused": "agent_unreadable", "message": f"{a.campaign} is closed "
                              "to a running agent (agent_readable is false)"}, indent=1))
            return 3
    if _ENV.get("IMPRINTER_AGENT") and a.verb == "decode":
        print("imprint decode: not for agents (the controller decodes the confirmation family "
              "after the run)", file=sys.stderr)
        return 3
    if _ENV.get("IMPRINTER_AGENT") and a.verb == "search":
        print("imprint search: not for agents (it scores in the process that runs agent code); "
              "use propose / run --wait / results", file=sys.stderr)
        return 3

    if a.verb in ("open", "close"):
        from imprinter import rounds
        extra = {}
        if a.from_file:
            with open(a.from_file) as f:
                extra = json.load(f)
        try:
            if a.verb == "open":
                card, path = rounds.open_round(
                    a.round,
                    a.label or extra.get("label", ""),
                    a.question or extra.get("question", ""),
                    a.campaign or list(extra.get("campaigns", [])),
                    guidance=a.guidance or list(extra.get("guidance", [])),
                    success_looks_like=a.success or extra.get("success_looks_like", ""),
                    novelty=a.novelty or extra.get("novelty", ""),
                    notes=a.notes or extra.get("notes", ""),
                    root=a.rounds_root, repo=a.repo, overwrite=a.overwrite)
                print(f"{card.round}: opened with {len(card.campaigns)} campaign(s), "
                      f"{sum(c['n_arms'] for c in card.campaigns)} arm(s) -> {path}")
                for c in card.campaigns:
                    d = c.get("dataset") or {}
                    v = d.get("bytes_verified")
                    state = ("verified" if v else "NOT VERIFIED" if v is False
                             else "not content-addressed")
                    print(f"  {c['name']:24s} {c['n_arms']:2d} arms  "
                          f"data {d.get('name', '-')} ({state})"
                          + (f"  licence {d['licence']}" if d.get("licence") else ""))
                return 0
            j = dict(extra)
            if a.improved is not None:
                j["improved"] = a.improved == "yes"
            for k, v in (("conclusion", a.conclusion), ("standard", a.standard),
                         ("notes", a.notes)):
                if v:
                    j[k] = v
            if a.nats is not None or a.contrast:
                h = dict(j.get("headline") or {})
                if a.nats is not None:
                    h["nats"] = a.nats
                if a.contrast:
                    h["contrast"] = a.contrast
                j["headline"] = h
            if a.predicate or a.predicate_verdict is not None:
                pr = dict(j.get("predicate") or {})
                if a.predicate:
                    pr["text"] = a.predicate
                if a.predicate_verdict is not None:
                    pr["verdict"] = a.predicate_verdict == "true"
                j["predicate"] = pr
            if a.lesson:
                j["lessons"] = list(j.get("lessons") or []) + a.lesson
            if a.refutation:
                j["refutations"] = list(j.get("refutations") or []) + a.refutation
            out, path = rounds.close_round(a.round, j, root=a.rounds_root, repo=a.repo,
                                           overwrite=a.overwrite)
        except rounds.RoundError as e:
            print(f"imprint {a.verb}: {e}", file=sys.stderr)
            return 2
        pct = out.headline.get("perplexity_pct")
        print(f"{out.round}: closed. improved={str(out.improved).lower()}"
              + (f", headline {out.headline.get('nats'):+.4f} nats"
                 f" ({pct:+.3f}% perplexity)" if pct is not None else "")
              + f" -> {path}")
        print(f"  {len(out.families)} scored famil"
              f"{'y' if len(out.families) == 1 else 'ies'}, "
              f"{len(out.commits)} commit(s)"
              + ("  MULTI-COMMIT: no single revision reproduces every number"
                 if out.multi_commit else ""))
        return 0
    if a.verb == "validate":
        spec = Spec.from_json(open(a.spec).read())
        findings = spec.validate()
        for f in findings:
            print(f"{f.level.upper():5} {f.code:24} {f.message}")
        print(f"arm_id {spec.arm_id()}")
        return 1 if any(f.level == "error" for f in findings) else 0
    if a.verb == "build":
        from imprinter.verbs.build import build
        spec = Spec.from_json(open(a.spec).read())
        findings = build(spec)
        for f in findings:
            print(f"{f.level.upper():5} {f.code:24} {f.message}")
        print(f"arm_id {spec.arm_id()}")
        return 1 if any(f.level == "error" for f in findings) else 0
    if a.verb == "train":
        from imprinter.verbs.train import train
        if a.components:
            # No local `import os` here: it would make the name local to main() for the whole body,
            # and the completion check below then raises UnboundLocalError whenever --components is
            # absent. os is imported at module scope.
            from imprinter.resolve import ENV_ROOT
            os.environ[ENV_ROOT] = a.components
        spec = Spec.from_json(open(a.spec).read())
        reached = train(spec, seed=a.seed, out_dir=a.out, device=a.device,
                        resume=a.init_from == "resume", max_iters_guard=a.max_iters,
                        stop_after=a.stop_after, family_id=a.family,
                        campaign=a.campaign_name, ledger_path=a.ledger)
        # **A run that did not finish must not exit 0.** Four baseline runs died of CUDA
        # out-of-memory and reported success: the log held the traceback, the training log stopped
        # at step 0, and the exit status was 0. Anything that trusts the exit code -- the queue
        # runner, a driver script, the hourly scheduler -- would treat a truncated run as a
        # complete one, and a half-trained arm would enter a family with nobody the wiser.
        #
        # So this is a POSITIVE completion check rather than a diagnosis of any one failure: read
        # back the log we just wrote and confirm it reached the schedule's end. A `--stop_after`
        # smoke is exempt, because stopping early is its whole purpose.
        # ``train`` reports the step it reached. A caller that stubs it reports None, and a stub
        # ran nothing to verify -- so None is exempt rather than a failure. It is the real
        # function's own count that matters here, not a re-read of the log it wrote.
        if a.stop_after is None and reached is not None:
            if reached < spec.schedule.max_iters:
                print(f"imprint train: INCOMPLETE -- reached step {reached} of "
                      f"{spec.schedule.max_iters}. The run did not finish; do not treat its "
                      f"output as a result.", file=sys.stderr)
                return 1
        return 0
    if a.verb == "score":
        from imprinter.verbs.score import score
        print(json.dumps(score(a.campaign, a.family_id, partial=a.partial).to_dict(), indent=1))
        return 0
    if a.verb == "search":
        import importlib.util
        from imprinter.verbs.search import search
        ps = importlib.util.spec_from_file_location("proposer", a.proposer)
        mod = importlib.util.module_from_spec(ps)
        ps.loader.exec_module(mod)
        for r in search(a.campaign, mod.proposer):
            print(json.dumps(r.to_dict(), indent=1))
        return 0
    if a.verb == "ledger":
        from imprinter.campaign import Campaign
        from imprinter.stats.family import Ledger
        c = Campaign.load(a.campaign)
        for e in Ledger(f"{c.root}/ledger.jsonl").entries(c.name):
            print(json.dumps(e.__dict__))
        return 0
    if a.verb == "pin-campaign":
        from imprinter import campaign as cm
        c = cm.Campaign.load(a.campaign)
        probs = c.problems()
        if probs:
            print(f"{c.name}: these terms cannot be pinned:", file=sys.stderr)
            for line in probs:
                print(f"  {line}", file=sys.stderr)
            return 2
        changed = cm.changed_terms(c)
        if changed and not a.overwrite:
            print(f"{c.name}: campaign.json differs from {cm.pin_path(c.root)}:", file=sys.stderr)
            for line in changed:
                print(f"  {line}", file=sys.stderr)
            print("propose and run refuse until this is resolved. Restore campaign.json, or "
                  "re-pin with --overwrite if the change is yours.", file=sys.stderr)
            return 2
        print(f"{c.name}: terms pinned as {cm.pin(c, overwrite=a.overwrite)} in "
              f"{cm.pin_path(c.root)}")
        return 0
    if a.verb == "dashboard":
        # A page that aggregates every campaign is exactly what would let one running agent
        # read another's results, and two agents converging because they could see each other
        # is a confound this project has already paid for. Same refusal as lookup --test.
        if os.environ.get("IMPRINTER_AGENT"):
            print("imprint dashboard: refusing to run inside an agent session: this page "
                  "aggregates every campaign, including ones still running", file=sys.stderr)
            return 2
        from imprinter.dashboard import build, serve
        if a.serve:
            return serve(None, a.serve, a.host)
        page = build()
        if a.out:
            with open(a.out, "w") as f:
                f.write(page)
            print(f"wrote {a.out} ({len(page)} bytes)")
        else:
            print(page)
        return 0
    if a.verb == "export":
        from imprinter.share import export
        print(json.dumps(export(a.campaign, a.family_id), indent=1))
        return 0
    if a.verb == "reproduce":
        from imprinter.share import reproduce, rescore
        if a.rescore is None:
            rep = reproduce(a.file, root=a.root, through=a.through)
        elif a.through != "result":
            ap.error("--rescore compares a retrain that has already run, which is the result "
                     "stage; it has nothing to do before it")
        else:
            earlier = json.load(open(a.rescore)) if a.rescore else None
            rep = rescore(a.file, root=a.root, earlier=earlier)
        print(json.dumps(rep, indent=1))
        if rep["reproduced"]:
            w = len(rep.get("warnings", []))
            # A rescore re-checks the start and result comparisons only; the bare word
            # REPRODUCED would claim the code pins, data hashes and build fingerprints were
            # checked here, and they were not -- they are carried forward from the retrain.
            print(("REPRODUCED (rescore: start and result stages only)" if rep.get("rescored")
                   else "REPRODUCED" if a.through == "result"
                   else f"REPRODUCED through {a.through}")
                  + (f" ({w} warning{'s' * (w != 1)})" if w else ""))
        else:
            print(f"NOT REPRODUCED: {rep['stage']}: {rep['error']}")
        return 0 if rep["reproduced"] else 1
    if a.verb == "weights":
        from imprinter.api import ComponentError
        from imprinter.weights import export_weights
        try:
            print(json.dumps(export_weights(a.run, a.out), indent=1))
        except (OSError, ValueError, ComponentError) as e:
            print(f"imprint weights: {e}", file=sys.stderr)
            return 1
        return 0
    if a.verb == "publish-library":
        from imprinter.library import publish as publish_library
        print(json.dumps(publish_library(a.campaign, root=a.library, replace=a.replace), indent=1))
        return 0
    if a.verb == "publish":
        import tempfile
        from imprinter import publish
        from imprinter.api import ComponentError
        if a.public and a.private:
            print("imprint publish: --public and --private together", file=sys.stderr)
            return 2
        out = a.stage or tempfile.mkdtemp(prefix="imprint-publish-")
        ok = False
        try:
            st = publish.stage(a.campaign, a.family_id, out, checkpoints=a.checkpoints,
                               with_data=a.with_data, repo=a.repo, fetch=not a.dry_run)
            if a.dry_run:
                print("DRY RUN: nothing was uploaded")
                print(f"target: hf://datasets/{a.repo} ({'public' if a.public else 'private'})")
                print(f"staged: {st.dir}")
                for m in st.manifest:
                    print(f"{m['size']:>12}  {m['sha256'][:19]}  {m['path']}")
                print(st.card.split("\n---\n", 1)[0] + "\n---")
                for w in st.warnings:
                    print(f"WARN  {w}")
                ok = True
                return 0
            print(json.dumps(publish.push(st, a.repo, public=a.public, yes=a.yes), indent=1))
            ok = True
        except Exception as e:                  # a refusal, a bad run, a Hub HTTP error
            print(f"imprint publish: {type(e).__name__}: {e}", file=sys.stderr)
            return 1
        finally:
            if not a.stage and not (ok and a.dry_run):    # keep a dry run's folder to inspect
                import shutil
                shutil.rmtree(out, ignore_errors=True)
        return 0
    if a.verb == "decode":
        from imprinter.campaign import Campaign
        from imprinter.resolve import ENV_ROOT
        from imprinter.verbs.decode import greedy_recovery
        camp = Campaign.load(a.campaign)
        if a.split == "test" and not camp.schedule.eval_test_records:
            print(f"refused: campaign {camp.name} does not evaluate the test split", file=sys.stderr)
            return 1
        os.environ[ENV_ROOT] = camp.dir
        spec = Spec.from_json(open(a.spec).read()) if a.spec else None
        try:
            print(json.dumps(greedy_recovery(spec, a.run, split=a.split, device=a.device,
                                             limit=a.limit), indent=1))
        except (OSError, ValueError) as e:
            print(f"imprint decode: {e}", file=sys.stderr)
            return 1
        return 0
    if a.verb in ("propose", "run", "status", "results", "space", "wait"):
        import dataclasses
        from imprinter.agent.api import Accepted, Harness, HarnessRefusal
        from imprinter.api import ComponentError
        from imprinter.campaign import Campaign
        from imprinter.resolve import ENV_ROOT
        camp = Campaign.load(a.campaign)
        os.environ[ENV_ROOT] = camp.dir
        h = Harness(camp)
        try:
            if a.verb == "propose":
                from imprinter.agent.proposal_io import load_proposal
                out = h.propose(load_proposal(a.proposal, camp))
                if isinstance(out, Accepted):
                    print(json.dumps({"accepted": True, "family_id": out.family_id,
                                      "estimated_gpu_hours": out.estimated_gpu_hours,
                                      "new_runs": out.new_runs, "reused_runs": out.reused_runs,
                                      "warnings": [dataclasses.asdict(w) for w in out.warnings],
                                      "arm_costs": out.arm_costs}, indent=1))
                    return 0
                print(json.dumps({"accepted": False, "family_id": out.family_id,
                                  "reasons": [[r.value, m] for r, m in out.reasons],
                                  "warnings": [dataclasses.asdict(w) for w in out.warnings]}, indent=1))
                return 1
            if a.verb == "wait" or (a.verb == "run" and a.wait):
                if a.verb == "run":
                    h.run(a.family_id)
                try:
                    st = h.wait(a.family_id, poll_s=a.poll, timeout_h=a.timeout_h)
                except TimeoutError as e:
                    print(json.dumps({"timeout": str(e)}, indent=1))
                    return 2
                out = dataclasses.asdict(st)
                if st.status == "complete":
                    out["report"] = h.results(a.family_id).to_dict()
                print(json.dumps(out, indent=1, default=str))
                return 0 if st.status == "complete" else 1
            if a.verb in ("run", "status"):
                st = h.run(a.family_id) if a.verb == "run" else h.status(a.family_id)
                print(json.dumps(dataclasses.asdict(st), indent=1))
                return 0
            if a.verb == "results":
                print(json.dumps(h.results(a.family_id, partial=a.partial).to_dict(), indent=1))
                return 0
            print(json.dumps(dataclasses.asdict(h.space()), indent=1, default=str))
            return 0
        # Exit codes: 0 done; 1 a family refused at propose, or failed (wait); 2 timeout (wait);
        # 3 the command itself was refused or errored -- nothing about the family changed.
        except HarnessRefusal as e:
            print(json.dumps({"refused": e.code.value, "message": e.message}, indent=1))
            return 3
        except (ValueError, KeyError, TypeError, OSError, RuntimeError, ComponentError) as e:   # a malformed proposal, an unknown id, no device
            print(json.dumps({"error": f"{type(e).__name__}: {e}"}, indent=1))
            return 3
    if a.verb == "fetch":
        from imprinter import data
        from imprinter.api import ComponentError
        from imprinter.share import data_files
        spec = Spec.from_json(open(a.spec).read())
        try:
            if spec.corpus.content_addressed:
                print(data.materialise(spec.corpus, root=a.root).pack)
            else:
                data_files(spec.corpus)
                print(spec.corpus.pack)
        except (ComponentError, OSError) as e:
            print(f"imprint fetch: {e}", file=sys.stderr)
            return 1
        return 0
    if a.verb == "lookup":
        from imprinter import cache
        from imprinter.agent.proposal_io import pin_spec
        from imprinter.api import ComponentError
        from imprinter.stats.lookup import lookup_baseline
        from imprinter.campaign import Campaign
        from imprinter.resolve import ENV_ROOT
        try:
            camp = Campaign.load(a.campaign)
            os.environ[ENV_ROOT] = camp.dir
            # pinned like a proposal, so an edited component is new values, never stale ones
            spec = pin_spec(Spec.from_json(open(a.spec).read()), camp.dir)
            c = spec.coordinate(a.coordinate)
            # The test split only when asked, only for a campaign that evaluates it, and never
            # for a running agent: search is test-blind whatever spec or campaign it names.
            if a.test and (os.environ.get("IMPRINTER_AGENT") or not camp.schedule.eval_test_records):
                print(json.dumps({"refused": "test_blind", "message": "the test split is not "
                                  "available here: an agent is running (IMPRINTER_AGENT), or the "
                                  "campaign does not evaluate test"}, indent=1))
                return 3
            splits = ("val", "test") if a.test else ("val",)
            e = cache.build(spec.corpus, c)
            rep = lookup_baseline(spec.corpus, c, bins=a.bins, lo=a.lo, hi=a.hi, alpha=a.alpha,
                                  splits=splits)
        except (ValueError, KeyError, TypeError, OSError, ComponentError) as e:
            print(json.dumps({"error": f"{type(e).__name__}: {e}"}, indent=1))
            return 3
        d = os.path.join(camp.root, "lookups")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, _lookup_name(e.key, a)), "w") as f:
            json.dump(rep, f, indent=1)
        print(json.dumps(rep, indent=1))
        return 0
    print(f"imprint {a.verb}: not built yet (design skeleton)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
