"""The campaign library: a finished campaign published as prior work, with every held-out test
number removed, the kept components carried by content, and the entry read-only afterwards."""
import json
import os
import stat

import pytest

from imprinter.api import ComponentError
from imprinter.library import entries, publish
from tests.refs import depth_coord, seq_coord, synth_spec
from tests.test_api_propose import harness, proposal
from tests.test_score_run import fake_logs

COMP = '''
import numpy as np
from imprinter import api


@api.coordinate(api=1, version=1, kind=api.Kind.METRIC)
def parity(rec):
    return (np.arange(rec.n_tokens) % 2).astype(np.int64)
'''


def finished(tmp_path, cache_dir, with_component=True):
    h, corpus = harness(tmp_path)
    if with_component:
        (tmp_path / "components").mkdir(exist_ok=True)
        (tmp_path / "components" / "par.py").write_text(COMP)
    out = h.propose(proposal({"seq": synth_spec(corpus, seq_coord()),
                              "depth": synth_spec(corpus, seq_coord(), depth_coord())}))
    fake_logs(h, out.family_id, {"seq": 3.0, "depth": 2.9})
    h.results(out.family_id)                      # marks it complete, writes scored/<fid>.json
    (tmp_path / "notes.md").write_text("# notes\nwhat I believe\n")
    return h, out.family_id, str(tmp_path / "campaign.json")


def test_an_entry_carries_notes_components_and_validation_only(tmp_path, cache_dir):
    h, fid, cpath = finished(tmp_path, cache_dir)
    lib = str(tmp_path / "lib")
    man = publish(cpath, root=lib)
    d = os.path.join(lib, "synth")
    assert man["campaign"] == "synth" and man["validation_only"] is True
    assert man["verdicts"][fid] is True and os.path.exists(os.path.join(d, "notes.md"))
    comp = list(man["components"])
    assert len(comp) == 1 and comp[0].endswith("-par.py")
    assert man["components"][comp[0]]["sha256"].startswith("sha256:")
    body = open(os.path.join(d, "components", comp[0])).read()
    assert body == COMP                                        # byte-identical, by content
    rep = json.load(open(os.path.join(d, "families", f"{fid}.json")))
    assert rep["rows"], "the validation contrast was dropped too"
    blob = json.dumps(rep)
    assert "test_nats_tok" not in blob and "test_acc" not in blob
    assert [m for m in entries(lib)] == [man] or entries(lib)[0]["campaign"] == "synth"


def test_test_contrasts_and_test_curve_fields_are_stripped(tmp_path, cache_dir):
    """A confirmation-style family: its test contrasts must not reach the library at all."""
    import dataclasses
    h, corpus = harness(tmp_path)
    p = proposal({"seq": synth_spec(corpus, seq_coord()),
                  "depth": synth_spec(corpus, seq_coord(), depth_coord())})
    extra = dataclasses.replace(p.contrasts[0], metric="test_nats_tok", split="test",
                                label="depth vs seq [test]")
    out = h.propose(dataclasses.replace(p, contrasts=p.contrasts + (extra,)))
    fam, _ = h._load(out.family_id)
    state = {}
    for name, spec in fam.arms.items():
        for s in fam.seeds:
            d = h._run_dir(spec.arm_id(), s)
            os.makedirs(d, exist_ok=True)
            v = (3.0 if name == "seq" else 2.9) + 0.001 * s
            with open(f"{d}/train.jsonl", "w") as f:
                f.write(json.dumps({"step": 0, "val_nats_tok": 4.0, "test_nats_tok": 4.1}) + "\n")
                f.write(json.dumps({"step": spec.schedule.max_iters, "val_nats_tok": v,
                                    "test_nats_tok": v + 0.05}) + "\n")
            state[f"{spec.arm_id()}_s{s}"] = {"status": "done"}
    json.dump(state, open(f"{h.root}/jobs.json.state.json", "w"))
    h.results(out.family_id)
    (tmp_path / "notes.md").write_text("x\n")
    lib = str(tmp_path / "lib")
    man = publish(str(tmp_path / "campaign.json"), root=lib)
    rep = json.load(open(os.path.join(lib, "synth", "families", f"{out.family_id}.json")))
    assert rep["dropped_test_contrasts"] == 1
    assert [r["contrast"] for r in rep["rows"]] == ["depth vs seq"]
    assert "test_nats_tok" not in json.dumps(rep)
    assert man["verdicts"][out.family_id] is not None


def test_an_entry_is_read_only_and_not_overwritten_by_accident(tmp_path, cache_dir):
    h, fid, cpath = finished(tmp_path, cache_dir)
    lib = str(tmp_path / "lib")
    publish(cpath, root=lib)
    f = os.path.join(lib, "synth", "notes.md")
    assert not (os.stat(f).st_mode & stat.S_IWUSR), "a library entry must not be writable"
    with pytest.raises(ComponentError) as e:
        publish(cpath, root=lib)
    assert "replace=True" in e.value.message
    publish(cpath, root=lib, replace=True)          # explicit replacement works
    assert os.path.exists(f)


def test_an_unfinished_campaign_is_not_published(tmp_path, cache_dir):
    h, corpus = harness(tmp_path)
    h.propose(proposal({"seq": synth_spec(corpus, seq_coord()),
                        "depth": synth_spec(corpus, seq_coord(), depth_coord())}))
    with pytest.raises(ComponentError) as e:
        publish(str(tmp_path / "campaign.json"), root=str(tmp_path / "lib"))
    assert "no complete family" in e.value.message


def test_the_conclusion_is_cut_and_a_test_leak_refuses_publication(tmp_path, cache_dir):
    """The agent's search notes are validation-only by construction; its conclusion is the
    confirmation write-up and carries test figures. The conclusion is cut, and anything still
    naming a test metric refuses outright rather than publishing a leak."""
    from imprinter.library import notes_for_library
    text = ("# notes\n\n## Families\n| 001 | val -0.1 |\n\n"
            "## Conclusion\n| avail vs dihedral [test] | -0.2256 |\ntest_nats_tok 2.23\n")
    cut = notes_for_library(text)
    assert "## Families" in cut and "val -0.1" in cut
    assert "test_nats_tok" not in cut and "[test]" not in cut and "-0.2256" not in cut
    h, fid, cpath = finished(tmp_path, cache_dir)
    (tmp_path / "notes.md").write_text(text)
    lib = str(tmp_path / "lib")
    publish(cpath, root=lib)                              # the conclusion is cut: this is fine
    assert "Conclusion" not in open(os.path.join(lib, "synth", "notes.md")).read()
    # a test figure outside the conclusion must stop publication, not be published
    (tmp_path / "notes.md").write_text("# notes\nfamily 002 reached test_nats_tok 2.9\n")
    with pytest.raises(ComponentError) as e:
        publish(cpath, root=lib, replace=True)
    assert "validation figures only" in e.value.message and "test_nats_tok" in e.value.message


def test_a_confirmation_can_be_published_at_all(tmp_path):
    """Found in review: a real confirmation family could not be published. Its test contrast
    rows were dropped correctly, and then its PREDICATE -- which names those contrasts, labels
    and all -- tripped the leak scan, which is the scan firing on a name rather than a number.
    The label is redacted and the entry says so; the scan stays strict."""
    from imprinter import library
    rep = {"verdict": True,
           "predicate": ("mean('a vs b [test]') < 0 and q('a vs b [test]') < 0.05 and "
                         "mean('c vs b [test]') < 0"),
           "hypothesis": "Each finalist lowers held-out test loss.",
           "rows": [{"contrast": "a vs b [test]",
                     "result": {"mean": -0.2, "n": 5, "metric": "test_nats_tok"}},
                    {"contrast": "a vs b",
                     "result": {"mean": -0.1, "n": 5, "metric": "val_nats_tok"}}],
           "per_seed": {"a": {"5": 2.5}}, "step0": {"a": {"5": 3.0}}}
    out = library._validation_only(rep)
    assert out["dropped_test_contrasts"] == 1
    assert [r["contrast"] for r in out["rows"]] == ["a vs b"]
    assert "[test]" not in json.dumps(out), out["predicate"]
    assert library.REDACTED_LABEL in out["predicate"] and "test_labels_redacted" in out
    # and the numbers that must never travel are still gone
    assert "per_seed" not in out and "step0" not in out
