"""``imprint search <proposer>``: the agent loop, driven by Harness.search. The proposer is
any callable producing Proposals from the SearchSpace and prior reports; the harness owns
validation, scheduling, scoring and the ledger."""
from __future__ import annotations

from imprinter.agent.api import Harness


def search(campaign_path: str, proposer) -> list:
    from imprinter.campaign import Campaign
    return Harness(Campaign.load(campaign_path)).search(proposer)
