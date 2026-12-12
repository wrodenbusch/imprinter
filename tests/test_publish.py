# tests/test_publish.py
"""imprint publish, without touching the network: the staged folder (card, tables, experiment,
weights), the leak/secret/pickle scan, the licence gate, private-by-default, the existing-public
refusal, one family per repo, and --dry-run never constructing an HfApi."""
import json
import os
import shutil

import pytest

pytest.importorskip("pyarrow")
from imprinter import publish
from imprinter.api import ComponentError
from tests.fakehub import FakeHub
from tests.test_data_hub import hub_repo
from tests.refs import GEOM, SCHED, depth_coord, seq_coord, synth_spec


class FakeApi:
    def __init__(self, existing=None):
        self.existing, self.calls = existing, []

    def repo_info(self, repo_id, repo_type=None):
        self.calls.append(("repo_info", repo_id, repo_type))
        if self.existing is None:
            from huggingface_hub.errors import RepositoryNotFoundError
            e = RepositoryNotFoundError.__new__(RepositoryNotFoundError)   # its __init__ wants
            Exception.__init__(e, "absent")                                # a live HTTP response
            raise e
        return self.existing

    def create_repo(self, repo_id, **kw):
        self.calls.append(("create_repo", repo_id, kw))
        self.existing = type("Info", (), {"private": kw["private"], "sha": None})()

    def upload_folder(self, **kw):
        self.calls.append(("upload_folder", kw))
        return type("Commit", (), {"oid": "f" * 40, "commit_url": "https://hf/commit"})()

    def upload_file(self, **kw):
        self.calls.append(("upload_file", kw))
        return type("Commit", (), {"oid": "e" * 40, "commit_url": "https://hf/commit2"})()

    def hf_hub_download(self, **kw):
        raise FileNotFoundError


@pytest.fixture(autouse=True)
def _clean_source(monkeypatch):
    """A publish refuses a dirty source tree: the code pin comes from HEAD's package trees, so
    uncommitted changes mean the artefact names a commit that does not identify the code that
    made it. Whether THIS checkout is dirty is a property of whoever runs the tests, not of the
    code under test, so every test here reports a clean one and the refusal gets its own test."""
    from imprinter import share
    real = share.source_identity
    monkeypatch.setattr(share, "source_identity",
                        lambda *a, **k: {**real(*a, **k), "dirty": False})


@pytest.fixture
def family(tmp_path, cache_dir, monkeypatch):
    from imprinter import data
    from imprinter.agent.api import Accepted, Harness
    from imprinter.campaign import Campaign
    from tests.test_api_propose import proposal
    from tests.test_score_run import fake_logs
    hub = FakeHub(tmp_path / "hub")
    monkeypatch.setattr(data, "_snapshot_download", hub.snapshot_download)
    c = hub_repo(tmp_path, hub)
    camp = Campaign("synth", str(tmp_path / "runs"), c, GEOM, SCHED, 100.0, 0.01, (0, 1, 2),
                    {"declared": 0.01}, data_source=c.source,
                    data_licence={"spdx": "CC-BY-4.0", "redistributable": True, "tags": ["synthetic"],
                                  "attribution": "Synthetic test data."})
    p = tmp_path / "campaign.json"
    p.write_text(camp.to_json())
    h = Harness(Campaign.load(str(p)))
    out = h.propose(proposal({"seq": synth_spec(c, seq_coord()),
                              "depth": synth_spec(c, seq_coord(), depth_coord())}, seeds=(0, 1, 2)))
    assert isinstance(out, Accepted), out
    fake_logs(h, out.family_id, {"seq": 3.0, "depth": 2.9})
    return str(p), out.family_id, tmp_path


def test_stage_builds_card_tables_and_experiment(family):
    path, fid, tmp = family
    s = publish.stage(path, fid, str(tmp / "stage"))
    names = {m["path"] for m in s.manifest}
    assert {"README.md", "experiment.json", "results/contrasts.parquet", "results/per_seed.parquet",
            "results/curves.parquet"} <= names
    assert not any(n.startswith(("data/", "checkpoints/")) for n in names)    # nothing unasked
    for needle in (fid, "depth vs seq", "Synthetic test data.", "CC-BY-4.0", "seeds", "The metric is a proxy"):
        assert needle in s.card, needle
    assert s.card.startswith("---\n") and "configs:" in s.card
    assert publish.scan(s.dir) == []


def test_scan_finds_paths_secrets_and_pickles(tmp_path):
    d = tmp_path / "stage"
    d.mkdir()
    (d / "a.md").write_text(f"see {os.path.expanduser('~')}/x and /mnt/ai/packs/y\n")
    (d / "b.json").write_text(json.dumps({"t": "hf_" + "A" * 34}))
    (d / "w.pt").write_bytes(b"PK\x03\x04")
    found = "\n".join(publish.scan(str(d)))
    # JSON that parses is reported as :json:, not by line: it is scanned decoded
    assert "a.md:1" in found and "b.json:json" in found and "w.pt" in found


def test_private_by_default_and_never_into_an_existing_public_repo(family, monkeypatch):
    import sys
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    path, fid, tmp = family
    s = publish.stage(path, fid, str(tmp / "stage"))
    api = FakeApi()
    out = publish.push(s, "me/fam", yes=True, api=api)
    create = [c for c in api.calls if c[0] == "create_repo"][0]
    assert create[2]["private"] is True and create[2]["repo_type"] == "dataset"
    up = [c for c in api.calls if c[0] == "upload_folder"][0][1]
    assert up["folder_path"] == s.dir and "delete_patterns" not in up and out["hf"].startswith("hf://datasets/me/fam@")
    public = FakeApi(existing=type("Info", (), {"private": False, "sha": "a" * 40})())
    with pytest.raises(ComponentError) as e:
        publish.push(s, "me/fam", yes=True, api=public)
    assert e.value.code == "PUBLISH_PUBLIC_EXISTS"
    assert not [c for c in public.calls if c[0] in ("create_repo", "upload_folder")]
    with pytest.raises(ComponentError) as e:
        publish.push(s, "me/fam2", yes=False, api=FakeApi())
    assert e.value.code == "PUBLISH_CONFIRM"


def test_data_needs_a_redistributable_licence(family, monkeypatch):
    path, fid, tmp = family
    s = publish.stage(path, fid, str(tmp / "with"), with_data=True)
    assert any(m["path"].startswith("data/") for m in s.manifest)
    from imprinter.campaign import Campaign
    c = Campaign.load(path)
    import dataclasses
    closed = tmp / "closed.json"
    closed.write_text(dataclasses.replace(c, data_licence={"spdx": "other", "redistributable": False}).to_json())
    with pytest.raises(ComponentError) as e:
        publish.stage(str(closed), fid, str(tmp / "closed"), with_data=True)
    assert e.value.code == "PUBLISH_LICENCE"


def test_dry_run_touches_no_network(family, monkeypatch, capsys):
    path, fid, tmp = family
    monkeypatch.setattr(publish, "_hf_api", lambda: (_ for _ in ()).throw(AssertionError("network")))
    from imprinter.cli import main
    assert main(["publish", fid, "--campaign", path, "--repo", "me/fam", "--dry-run",
                 "--stage", str(tmp / "dry")]) == 0
    out = capsys.readouterr().out
    assert "README.md" in out and "private" in out and "DRY RUN" in out


def test_never_into_a_repo_holding_another_family(family, tmp_path):
    path, fid, tmp = family
    s = publish.stage(path, fid, str(tmp / "stage"))
    other = {**s.family, "hypothesis": {**s.family["hypothesis"], "text": "something else"}}
    same = {**s.family, "notes": "edited notes: not part of the family id"}
    for fam, ok in ((other, False), (same, True), (None, False)):
        f = tmp / "remote.json"
        f.write_text(json.dumps({"experiment": {"family": fam}} if fam else {}))
        api = FakeApi(existing=type("Info", (), {"private": True, "sha": "b" * 40})())
        api.hf_hub_download = lambda **kw: str(f)
        if ok:
            publish.push(s, "me/fam", yes=True, api=api)
            up = [c for c in api.calls if c[0] == "upload_folder"][0][1]
            assert up["parent_commit"] == "b" * 40          # pinned to the revision it checked
        else:
            with pytest.raises(ComponentError) as e:
                publish.push(s, "me/fam", yes=True, api=api)
            assert e.value.code == "PUBLISH_OTHER_FAMILY"
            assert not [c for c in api.calls if c[0] in ("create_repo", "upload_folder")]


def test_the_card_names_the_commit_after_the_push(family):
    path, fid, tmp = family
    s = publish.stage(path, fid, str(tmp / "stage"), repo="me/fam")
    assert "hf://datasets/me/fam@<commit>/experiment.json" in s.card
    assert 'license: "cc-by-4.0"' in s.card                 # the Hub's lowercase ids
    api = FakeApi()
    out = publish.push(s, "me/fam", yes=True, api=api)
    card = [c for c in api.calls if c[0] == "upload_file"][0][1]
    assert card["parent_commit"] == out["commit"] and card["path_in_repo"] == "README.md"
    assert f"hf://datasets/me/fam@{out['commit']}/experiment.json".encode() in card["path_or_fileobj"]


def test_the_method_says_what_the_family_did(family):
    path, fid, tmp = family
    s = publish.stage(path, fid, str(tmp / "stage"))
    assert "read at each run's last validation milestone" in s.card     # the fixture is at="final"
    assert "never evaluated" in s.card or "is evaluated" in s.card
    assert "read at that selected step only" not in s.card


def test_unscored_family_is_refused(tmp_path, cache_dir, monkeypatch):
    from imprinter import data
    from imprinter.agent.api import Accepted, Harness
    from imprinter.campaign import Campaign
    from tests.test_api_propose import proposal
    hub = FakeHub(tmp_path / "hub")
    monkeypatch.setattr(data, "_snapshot_download", hub.snapshot_download)
    c = hub_repo(tmp_path, hub)
    camp = Campaign("synth", str(tmp_path / "runs"), c, GEOM, SCHED, 100.0, 0.01, (0, 1, 2),
                    {"declared": 0.01}, data_source=c.source)
    p = tmp_path / "campaign.json"
    p.write_text(camp.to_json())
    h = Harness(Campaign.load(str(p)))
    out = h.propose(proposal({"seq": synth_spec(c, seq_coord()),
                              "depth": synth_spec(c, seq_coord(), depth_coord())}, seeds=(0, 1, 2)))
    assert isinstance(out, Accepted)
    with pytest.raises(ComponentError) as e:                 # no runs at all: nothing to score
        publish.stage(str(p), out.family_id, str(tmp_path / "stage"))
    assert e.value.code == "PUBLISH_UNSCORED"
    assert not (tmp_path / "stage").exists() or os.listdir(tmp_path / "stage") == []


def test_scan_accepts_what_stage_writes_and_rejects_object_npy(tmp_path):
    import numpy as np
    d = tmp_path / "s"
    d.mkdir()
    np.save(d / "ok.npy", np.arange(3))
    np.save(d / "obj.npy", np.array([{"a": 1}], dtype=object), allow_pickle=True)
    found = publish.scan(str(d))
    assert found == ["obj.npy: pickle"]


def test_per_seed_is_what_the_score_selected(tmp_path, cache_dir, monkeypatch):
    """A best_val family whose validation minimum is mid-run (and tied): per_seed.parquet names
    the step the score selected, not the final one."""
    import dataclasses
    import pyarrow.parquet as pq
    from imprinter import data
    from imprinter.agent.api import Accepted, Harness
    from imprinter.campaign import Campaign
    from tests.test_api_propose import proposal
    hub = FakeHub(tmp_path / "hub")
    monkeypatch.setattr(data, "_snapshot_download", hub.snapshot_download)
    c = hub_repo(tmp_path, hub)
    camp = Campaign("synth", str(tmp_path / "runs"), c, GEOM, SCHED, 100.0, 0.01, (0, 1, 2),
                    {"declared": 0.01}, data_source=c.source)
    p = tmp_path / "campaign.json"
    p.write_text(camp.to_json())
    h = Harness(Campaign.load(str(p)))
    prop = proposal({"seq": synth_spec(c, seq_coord()),
                     "depth": synth_spec(c, seq_coord(), depth_coord())}, seeds=(0, 1, 2))
    prop = dataclasses.replace(prop, contrasts=tuple(dataclasses.replace(x, at="best_val")
                                                     for x in prop.contrasts))
    out = h.propose(prop)
    assert isinstance(out, Accepted), out
    fam, _ = h._load(out.family_id)
    state = {}
    for name, spec in fam.arms.items():
        for s in fam.seeds:
            d = h._run_dir(spec.arm_id(), s)
            os.makedirs(d, exist_ok=True)
            base = 0.0 if name == "seq" else -0.1
            with open(f"{d}/train.jsonl", "w") as f:
                for step, v in ((0, 4.0), (1, 2.5), (2, 2.5), (SCHED.max_iters, 3.0)):
                    f.write(json.dumps({"step": step, "val_nats_tok": v + base + 0.001 * s}) + "\n")
            state[f"{spec.arm_id()}_s{s}"] = {"status": "done"}
    json.dump(state, open(f"{h.root}/jobs.json.state.json", "w"))
    st = publish.stage(str(p), out.family_id, str(tmp_path / "stage"))
    rows = pq.read_table(os.path.join(st.dir, "results", "per_seed.parquet")).to_pylist()
    assert rows and all(r["step"] == 1 and r["at"] == "best_val" for r in rows)
    assert {round(r["value"], 3) for r in rows if r["arm"] == "seq"} == {2.5, 2.501, 2.502}


def test_scan_sees_through_encodings(tmp_path, monkeypatch):
    import numpy as np
    monkeypatch.setenv("SOME_API_TOKEN", 'abc"de\\fgh12')
    d = tmp_path / "s"
    d.mkdir()
    (d / "a.json").write_text(json.dumps({"x": "abc\"de\\fgh12"}))            # escaped secret
    (d / "b.json").write_text('{"p": "\\/home\\/someone\\/x"}')            # escaped path
    (d / "c.json").write_text('{"t": "hf_\\u0041' + "A" * 33 + '"}')            # escaped token
    (d / "w.txt").write_text("see C:\\Users\\x\n")
    dt = np.dtype([(f"f{i}", "f8") for i in range(40)] + [("o", "O")])           # header > 256 bytes
    np.save(d / "long.npy", np.zeros(1, dtype=dt), allow_pickle=True)
    found = "\n".join(publish.scan(str(d)))
    assert "a.json:json: secret" in found and "abc" not in found
    assert "b.json:json: local path" in found and "c.json:json: secret" in found
    assert "w.txt:1: local path" in found and "long.npy: pickle" in found


def test_single_quoted_paths_do_not_evade_the_scan(tmp_path):
    """A parked finding: the scan's patterns matched double-quoted forms only."""
    d = tmp_path / "s"
    d.mkdir()
    (d / "a.py").write_text("P = '/home/someone/secret/run'\nQ = \"/mnt/ai/x\"\n")
    found = "\n".join(publish.scan(str(d)))
    assert found.count("a.py:1: local path") == 1 and "a.py:2: local path" in found


def test_python_source_inside_json_is_not_a_windows_path(tmp_path):
    """The real refusal that stopped the first protein publish: an agent's component source
    travels inside experiment.json, and `if order.shape[1] == k:\\n` is, to a regex reading
    JSON's own escapes as content, a drive letter followed by a backslash. JSON that parses is
    scanned decoded and only decoded, so an escape is read as the character it stands for --
    and a path that is genuinely there is still found, however it was written."""
    d = tmp_path / "s"
    d.mkdir()
    src = "if order.shape[1] == k:\n    rows = idx[:, None]\n"
    (d / "experiment.json").write_text(json.dumps({"code": {"c.py": {"source": src}}}))
    assert publish.scan(str(d)) == []
    (d / "leaky.json").write_text(json.dumps({"code": {"c.py": {"source": src}},
                                              "where": "/home/someone/runs/x"}))
    (d / "drive.json").write_text(json.dumps({"p": "C:\\Users\\someone\\x"}))
    found = "\n".join(publish.scan(str(d)))
    assert "leaky.json:json: local path" in found, found
    assert "drive.json:json: local path" in found, found
    # a .json that does not parse keeps the line-by-line pass, numbers and all
    (d / "broken.json").write_text("{not json\n/home/someone/x\n")
    assert "broken.json:2: local path" in "\n".join(publish.scan(str(d)))


def test_any_absolute_path_is_refused_not_just_six_prefixes(tmp_path):
    """Found in review, with a working bypass. The scan promised to refuse "a local absolute
    path" and recognised six prefixes -- the places paths had happened to come from. A note or a
    licence attribution naming /srv/... or /data/... passed the gate it was meant to fail."""
    d = tmp_path / "s"
    d.mkdir()
    (d / "a.md").write_text("private training pack: /srv/imprinter/runs/private/ckpt.pt\n"
                            "and /data/lab/secrets\n")
    found = "\n".join(publish.scan(str(d)))
    assert "a.md:1: local path" in found and "a.md:2: local path" in found, found
    # and the things a published card is full of are not paths
    (d / "ok.md").write_text("\n".join([
        "https://huggingface.co/datasets/org/name", "hf://datasets/org/name@" + "0" * 40,
        "nats/token, and/or, a ratio of 1/2", "results/contrasts.parquet",
        "imprinter_extensions.cath:cath_pack", "file:components/env.py:hse", "CC-BY-4.0"]))
    assert [f for f in publish.scan(str(d)) if f.startswith("ok.md")] == []


def test_publish_refuses_a_dirty_source_tree(family, monkeypatch):
    """Found in review. reproduce reports uncommitted changes as a warning, which is right for a
    local check and wrong for a publish: the code pin is built from HEAD's package trees, so a
    dirty tree means the artefact names a commit that does not identify the code that made it --
    and that pin is the whole basis on which a stranger could re-run it."""
    from imprinter import share
    from imprinter.api import ComponentError
    real = share.source_identity
    monkeypatch.setattr(share, "source_identity",
                        lambda *a, **k: {**real(*a, **k), "dirty": True})
    path, fid, tmp = family
    with pytest.raises(ComponentError) as e:
        publish.stage(path, fid, os.path.join(tmp, "stage-dirty"), repo="o/r")
    assert e.value.code == "PUBLISH_UNPINNED" and "uncommitted" in str(e.value)
