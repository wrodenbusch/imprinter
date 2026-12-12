"""Milestone 1's specs, as code. Run to regenerate seq.json / depth.json (and, from Task 8 on,
campaign.json). topos sources: config/py_rope_seq.py and config/py_depth.py (release)."""
import os

from imprinter.spec import (Coordinate, Corpus, ExtractorRef, Geometry, InferenceMode,
                            InferenceRule, Kind, Provenance, RotaryAllocation, Schedule, Site,
                            Spec)

HERE = os.path.dirname(os.path.abspath(__file__))

CORPUS = Corpus("py", "/home/will/packs/py_ast_423k", "/home/will/packs/py_ast_423k_dompath",
                "astcompact", 1024, 32768, 0)
GEOM = Geometry(6, 2, 256)            # head_dim 128, 64 planes, ~4.7M non-embedding
SCHED = Schedule(records_per_step=256, token_budget=8192, max_iters=11200, learning_rate=1.2e-3,
                 min_lr=1.2e-4, warmup_iters=224, lr_decay_iters=11200, eval_interval=560,
                 eval_records=1024, weight_decay=0.1, grad_clip=1.0, betas=(0.9, 0.95),
                 lr_smoked=True, compile=True, micro_batch=2)
SEQ = Coordinate("seq", ExtractorRef("seq"), Kind.METRIC, Site.ROTARY,
                 RotaryAllocation(16, spectrum="geometric", presence=False, learned=False),
                 Provenance.DECLARED, InferenceRule(InferenceMode.FROM_PREFIX, parser="identity"),
                 why="topos rope_seq: sequence index on 16 geometric planes")
DEPTH = Coordinate("depth", ExtractorRef("depth"), Kind.METRIC, Site.ROTARY,
                   RotaryAllocation(2, spectrum="ladder", presence=False, learned=True),
                   Provenance.DERIVED,
                   InferenceRule(InferenceMode.FROM_PREFIX, parser="ast_stream"), range=23,
                   why="topos rope_depth: 16 + 2 = 18 of 64 planes rotate; no presence term")
ARMS = {
    "seq": Spec(CORPUS, GEOM, SCHED, (SEQ,), task="generate", name="m1_seq",
                notes="Port of topos-release/config/py_rope_seq.py."),
    "depth": Spec(CORPUS, GEOM, SCHED, (SEQ, DEPTH), task="generate", name="m1_depth",
                  notes="Port of topos-release/config/py_depth.py. Depth is FROM_PREFIX via "
                        "ast_stream, gated on measured agreement >= 99% (imprint build). The "
                        "loss contrast is teacher-forced; the generation claim is computability "
                        "of the coordinate, not sampled-generation quality."),
}

from imprinter.campaign import Campaign  # noqa: E402

CAMPAIGN = Campaign(
    name="m1-py-depth", root="/mnt/ai/imprinter/runs/m1-py-depth", corpus=CORPUS,
    geometry=GEOM, schedule=SCHED, budget_gpu_hours=16.0, hours_per_run=1.1,
    seeds_available=(0, 1, 2, 3, 4),
    floors={"pooled:py": 0.002035},
    ledger_chained=False,        # M1's ledger predates the hash chain
    notes="sd_paired pooled over the 25 py arms with >=5 finished seeds vs rope_seq in "
          "/mnt/ai/topos-runs/py (df 115). Budget: 10 runs x 1.1 h + margin for one retry wave.")

if __name__ == "__main__":
    for name, spec in ARMS.items():
        with open(os.path.join(HERE, f"{name}.json"), "w") as f:
            f.write(spec.to_json() + "\n")
        print(name, spec.arm_id())
    with open(os.path.join(HERE, "campaign.json"), "w") as f:
        f.write(CAMPAIGN.to_json())
