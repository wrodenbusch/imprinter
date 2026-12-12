"""Milestone 1's proposer: the one pre-registered family, then nothing. The hypothesis and
predicate are declared here, before any harness run exists."""
import os

from imprinter.agent.api import ArmProposal, Proposal
from imprinter.spec import Spec
from imprinter.stats.family import Contrast, Floor, Hypothesis

HERE = os.path.dirname(os.path.abspath(__file__))


def proposer(space, reports):
    # One family, ever: stand down if the ledger holds any non-refused entry (including
    # abandoned, whose GPU-hours are spent).
    if reports or any(e.status != "refused" for e in space.prior):
        return None
    arms = tuple(ArmProposal(a, Spec.from_json(open(os.path.join(HERE, f"{a}.json")).read()))
                 for a in ("seq", "depth"))
    return Proposal(
        campaign="m1-py-depth",
        hypothesis=Hypothesis(
            text="Reproduction of topos: on the Python AST pack, tree depth on 2 rotary planes "
                 "beside 16 sequence planes lowers validation loss against sequence alone "
                 "(topos: -0.0076304 nats/token, 5/5, paper Table 2).",
            predicate="mean('depth vs seq') < 0 and q('depth vs seq') < 0.05"),
        arms=arms,
        contrasts=(Contrast("depth", "seq", label="depth vs seq"),),
        seeds=(0, 1, 2, 3, 4),
        floor=Floor("pooled:py", space_floor(space)))


def space_floor(space):
    assert "pooled:py" in space.floor_sources
    return 0.002035
