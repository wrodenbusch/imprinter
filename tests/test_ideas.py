"""The operator's idea inbox: parsed, and matched against the agent's written verdicts."""
from imprinter import ideas

IDEAS = """# Ideas for this campaign

Filled in with the operator before the campaign starts. Answer every one.

## I1 -- rotary on ProGen2's free planes
ProGen2 rotates 32 of each 64-channel head, so half the planes are spare. Put the structure
coordinate there instead of through the embedding MLP: same information, same backbone.

## I2. an additive q/k term
Add a vector to q and k rather than rotating them. Needs a fourth hook.

### I3: metrical phase on the protein corpus
Is there an analogue of beat-in-bar here? Helix periodicity is 3.6 residues.

## I4 — the moonshot
Something that is not an embedding, a rotation or a scalar bias.
"""


def _write(d, ideas_text, notes=None):
    (d / "IDEAS.md").write_text(ideas_text)
    if notes is not None:
        (d / "notes.md").write_text(notes)
    return str(d)


def test_parses_ids_titles_and_bodies(tmp_path):
    got = ideas.read(_write(tmp_path, IDEAS))
    assert [i.id for i in got] == ["I1", "I2", "I3", "I4"]
    assert got[0].title == "rotary on ProGen2's free planes"
    assert got[1].title == "an additive q/k term"          # "I2. title"
    assert got[2].title == "metrical phase on the protein corpus"   # "### I3: title"
    assert got[3].title == "the moonshot"                  # em dash
    assert "half the planes are spare" in got[0].body
    assert "Helix periodicity" not in got[1].body          # bodies stop at the next heading
    assert all(not i.addressed for i in got)


def test_a_verdict_in_the_notes_addresses_an_idea(tmp_path):
    notes = """## Families

I1 tested: family 3c617aea55dd, -0.031 at 5/5 seeds.
- **I2** -- deferred: needs a fourth hook in CausalSelfAttention, which is a harness change.
I3 rejected: helix periodicity is content, not position; the model reads it off the residues.

Elsewhere I mention I4 without saying anything about it.
"""
    got = {i.id: i for i in ideas.read(_write(tmp_path, IDEAS, notes))}
    assert got["I1"].addressed and got["I1"].verdict.startswith("tested")
    assert got["I2"].addressed and "fourth hook" in got["I2"].verdict
    assert got["I3"].addressed and got["I3"].verdict.startswith("rejected")
    # The one that matters: a bare mention is not a verdict, or the check means nothing.
    assert not got["I4"].addressed

    s = ideas.summary(str(tmp_path))
    assert s["total"] == 4 and s["addressed"] == 3 and s["unaddressed"] == ["I4"]
    assert "I4 -- the moonshot" in ideas.brief(str(tmp_path))
    assert "no verdict yet" in ideas.brief(str(tmp_path))


def test_no_inbox_is_not_an_empty_inbox(tmp_path):
    """A campaign nobody wrote ideas for and an agent that answered all of them are different
    states; the dashboard shows the second and stays silent about the first."""
    assert ideas.read(str(tmp_path)) == [] and ideas.summary(str(tmp_path)) == {}
    assert ideas.brief(str(tmp_path)) == ""
    d = _write(tmp_path, "## I1 -- only one\nbody\n", "I1 tested: nothing came of it.")
    assert ideas.summary(d)["unaddressed"] == []
    assert ideas.brief(d) == "IDEAS.md: all 1 ideas have a verdict in notes.md."


def test_program_md_counts_as_notes(tmp_path):
    """Agents write their plan in program.md and their results in notes.md; a verdict reached
    while planning ("rejected: the harness cannot express it") is still a verdict."""
    (tmp_path / "IDEAS.md").write_text("## I1 -- a thing\nbody\n")
    (tmp_path / "program.md").write_text("I1 rejected: the attn_bias hook never sees queries.")
    assert ideas.read(str(tmp_path))[0].addressed
