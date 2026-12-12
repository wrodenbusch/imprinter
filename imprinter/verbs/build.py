"""``imprint build <spec.json>``: run every extractor the spec names, cache the values and
their stats, run the causality audit and the inference-contract checks, and re-validate the
spec against the measured stats. Writes nothing into the model; needs no GPU."""
from __future__ import annotations

from imprinter.spec import Finding, Spec


def build(spec: Spec, *, verify_sample: int = 300) -> list[Finding]:
    """Static findings; CONTRACT errors (an unknown parser); component errors (a coordinate,
    format or injection that does not resolve, code = the ComponentError code); then, after extraction, the
    stats findings -- including the FROM_PREFIX gate, fed by the parser agreement measured on
    the held-out split (contract.prefix_report, cached per entry and parser). Any error blocks
    train. Static, contract and component errors stop before any extraction."""
    import dataclasses

    from imprinter import cache, contract
    from imprinter.spec import InferenceMode
    static = spec.validate()
    problems = contract.check(spec)
    from imprinter import resolve
    comp = resolve.problems(spec)
    if any(f.level == "error" for f in static) or problems or comp:
        return (static + [Finding("error", "CONTRACT", p) for p in problems]
                + [Finding("error", code, msg) for code, msg in comp])
    stats, measured = {}, []
    for c in spec.coordinates:
        st = cache.build(spec.corpus, c, verify_sample=verify_sample).stats
        if c.at_inference.mode is InferenceMode.FROM_PREFIX:
            rep = contract.prefix_report(spec.corpus, c)
            st = dataclasses.replace(st, prefix_agreement=rep["agreement"])
            measured.append(Finding(
                "warn", "PREFIX_MEASURED",
                f"{c.name}: parser {rep['parser']} reproduces the training value on "
                f"{100 * rep['agreement']:.4f}% of {rep['tokens']:,} tokens in {rep['records']:,} "
                f"held-out records; disagreements by node type: {rep['causes'] or 'none'}", c.name))
        stats[c.name] = st
    return spec.validate(stats=stats) + measured
