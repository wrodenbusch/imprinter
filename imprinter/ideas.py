"""The operator's idea inbox for a campaign, and whether the agent answered it.

Why this exists. Autoresearch campaigns here are productive and badly aimed. Every reframing
that moved the project came from outside the agent loop -- the content-dependence error, the
Music Transformer width confound, the position-free baseline, the untested rotary route, the
cache cut -- and each arrived as a mid-campaign correction from the operator, which is the most
expensive channel available: the agent has already spent GPU-hours in the wrong direction, and
the correction costs a human's attention at an unpredictable moment.

So the channel is made explicit and up-front. ``IDEAS.md`` in the campaign directory is written
by the operator *before* the campaign starts, one idea per heading with an id. The agent must
reach a written verdict on every one -- tested, rejected with a reason, or deferred with what it
would cost -- and ``space()`` reports which ids it has not yet addressed, so an idea cannot be
quietly dropped.

Three things this is deliberately not.

**Not a work order.** An idea the agent tests and refutes is addressed, and an idea it rejects
on a good argument is addressed. The requirement is a verdict, not compliance; an operator who
wanted compliance would write the specs.

**Not the whole campaign.** The protocol's own generators still apply, and a campaign that only
drains the inbox has wasted the search. Room to explore is the point of running an agent at all.

**Not enforced by refusal.** Nothing here stops a proposal. Detecting "addressed" means reading
prose, and a harness that refuses on a regex over someone's notes would be both evadable and
infuriating. What it does is make the unaddressed count visible to the agent on every
``imprint space`` and to the operator on the dashboard, which is the honest amount of pressure
for a judgement a human has to make anyway.

Standard library only.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

#: An idea's heading: ``## I3 -- title`` or ``### I3. title``. The id is what the agent cites in
#: its verdict, so it is short, stable under editing, and not derived from the title (which the
#: operator may reword while filling the file in).
_HEAD = re.compile(r"^#{2,3}\s+(I\d+)\b[.:\s\u2013\u2014-]*(.*)$", re.MULTILINE)


@dataclass(frozen=True)
class Idea:
    id: str
    title: str
    body: str
    addressed: bool
    verdict: str = ""


def path(campaign_dir: str) -> str:
    return os.path.join(campaign_dir, "IDEAS.md")


def _notes(campaign_dir: str) -> str:
    out = []
    for n in ("notes.md", "program.md"):
        p = os.path.join(campaign_dir, n)
        if os.path.exists(p):
            try:
                out.append(open(p, errors="replace").read())
            except OSError:
                pass
    return "\n".join(out)


#: A verdict line in notes.md: the id, then one of the three words, then the reason. Requiring
#: the word is what makes "addressed" mean something -- an id mentioned in passing is not a
#: verdict, and this is the one piece of structure the agent is asked to produce.
_VERDICT = re.compile(r"^\s*[-*>|\s]*\**(I\d+)\**\s*[-:\u2013\u2014]*\s*\**"
                      r"(tested|rejected|deferred)\**\b(.*)$", re.MULTILINE | re.IGNORECASE)


def read(campaign_dir: str) -> list[Idea]:
    """Every idea in the campaign's IDEAS.md, with whether its notes carry a verdict."""
    p = path(campaign_dir)
    if not os.path.exists(p):
        return []
    try:
        text = open(p, errors="replace").read()
    except OSError:
        return []
    verdicts = {m.group(1).upper(): f"{m.group(2).lower()}{m.group(3)}".strip()
                for m in _VERDICT.finditer(_notes(campaign_dir))}
    heads = list(_HEAD.finditer(text))
    out = []
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        iid = m.group(1).upper()
        out.append(Idea(iid, m.group(2).strip(), text[m.end():end].strip(),
                        iid in verdicts, verdicts.get(iid, "")))
    return out


def summary(campaign_dir: str) -> dict:
    """``{}`` when the campaign has no inbox; otherwise the counts and the open ids.

    An empty dict and an inbox of zero unaddressed ideas are different states and read
    differently on the dashboard: the first is a campaign nobody wrote ideas for, the second is
    an agent that answered all of them.
    """
    ideas = read(campaign_dir)
    if not ideas:
        return {}
    open_ids = [i.id for i in ideas if not i.addressed]
    return {"total": len(ideas), "addressed": len(ideas) - len(open_ids),
            "unaddressed": open_ids,
            "titles": {i.id: i.title for i in ideas},
            "verdicts": {i.id: i.verdict for i in ideas if i.addressed}}


def brief(campaign_dir: str) -> str:
    """The inbox as the agent should see it in ``space()``: what to answer, and how."""
    s = summary(campaign_dir)
    if not s:
        return ""
    if not s["unaddressed"]:
        return f"IDEAS.md: all {s['total']} ideas have a verdict in notes.md."
    lines = [f"IDEAS.md: {len(s['unaddressed'])} of {s['total']} ideas have no verdict yet. "
             "Read the file; for each one write a line in notes.md of the form "
             "'I3 tested: <family id and number>' / 'I3 rejected: <why>' / "
             "'I3 deferred: <what it would cost>'. A reasoned rejection counts.",
             "Open:"]
    lines += [f"  {i} -- {s['titles'][i]}" for i in s["unaddressed"]]
    return "\n".join(lines)
