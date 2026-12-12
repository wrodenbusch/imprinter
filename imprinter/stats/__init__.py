"""Statistical hygiene as harness surfaces: paired seeds, resolution floor, declared families
with false-discovery-rate correction, curve scoring, and an audit that regenerates every
reported number from run logs. Standard library only."""
from imprinter.stats.paired import p_two_sided, t_sf, self_test, read_arm, paired_compare  # noqa: F401
from imprinter.stats.family import Family, Contrast, Hypothesis, Ledger, bh_qvalues  # noqa: F401
