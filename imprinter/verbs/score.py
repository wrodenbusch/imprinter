"""``imprint score <family_id>``: paired contrasts, q-values over the family, resolution
floor, curve flags, verdict, costs, ledger position. Refuses ragged and partial reads."""
from __future__ import annotations

from imprinter.stats.score import FamilyReport


def score(campaign_path: str, family_id: str, *, partial: bool = False) -> FamilyReport:
    from imprinter.agent.api import Harness
    from imprinter.campaign import Campaign
    return Harness(Campaign.load(campaign_path)).results(family_id, partial=partial)
