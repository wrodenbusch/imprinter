"""Content-addressed corpora and the Hub fetch, against a fake hub: ids follow the bytes and not
the path; only fingerprinted files are fetched; every file is re-hashed; a short sha is refused;
a format's builder is verified; export v2 -> reproduce through builds with no local paths."""
import dataclasses
import json
import os
import shutil

import pytest

from imprinter import cache, data, share
from imprinter.api import ComponentError
from imprinter.spec import Spec
from tests.fakehub import FakeHub
from tests.refs import depth_coord, make_synthetic, seq_coord, synth_spec

SHA = "0123456789abcdef0123456789abcdef01234567"


def hub_repo(tmp_path, hub, name="org/synth"):
    """A synthetic corpus published as a repo holding pack/ and structure/."""
    c = make_synthetic(tmp_path / "src")
    repo = tmp_path / "repo"
    shutil.copytree(c.pack, repo / "pack")
    shutil.copytree(c.structure, repo / "structure")
    uri = hub.publish(name, SHA, str(repo))
    files = share.data_files(c)
    assert set(files) == {k for k in files if k.startswith(("pack/", "structure/"))}
    return dataclasses.replace(c, source=uri, source_files=dict(files), files=dict(files))


@pytest.fixture
def hub(tmp_path, monkeypatch):
    h = FakeHub(tmp_path / "hub")
    monkeypatch.setattr(data, "_snapshot_download", h.snapshot_download)
    return h


def test_only_full_commits_of_dataset_repos(tmp_path):
    for bad in ("hf://datasets/a/b@main", "hf://datasets/a/b@0123abc", "hf://models/a/b@" + SHA,
                "hf://datasets/a/b", "https://huggingface.co/datasets/a/b"):
        with pytest.raises(ComponentError) as e:
            data.parse_source(bad)
        assert e.value.code == "DATA_SOURCE"
    assert data.parse_source(f"hf://datasets/a/b@{SHA}/sub/dir") == ("a/b", SHA, "sub/dir")


def test_fetch_downloads_only_fingerprinted_files_and_rehashes(tmp_path, hub):
    c = hub_repo(tmp_path, hub)
    (tmp_path / "hub" / "org/synth" / SHA / "extra.bin").write_bytes(b"not fingerprinted")
    root = data.fetch_hf(c.source, c.source_files)
    assert hub.calls[-1]["allow_patterns"] == sorted(c.source_files) and hub.calls[-1]["revision"] == SHA
    assert not os.path.exists(os.path.join(root, "extra.bin"))
    victim = os.path.join(tmp_path / "hub" / "org/synth" / SHA, next(iter(sorted(c.source_files))))
    with open(victim, "r+b") as f:                      # same size, different bytes
        b = f.read(1)
        f.seek(0)
        f.write(bytes([b[0] ^ 1]))
    shutil.rmtree(tmp_path / "hub" / "_snapshots")
    with pytest.raises(ComponentError) as e:
        data.fetch_hf(c.source, c.source_files)
    assert e.value.code == "DATA_MISMATCH"


def test_ids_follow_the_bytes_not_the_path(tmp_path, hub):
    c = hub_repo(tmp_path, hub)
    elsewhere = tmp_path / "copy"
    shutil.copytree(c.pack, elsewhere / "p")
    shutil.copytree(c.structure, elsewhere / "s")
    d = dataclasses.replace(c, pack=str(elsewhere / "p"), structure=str(elsewhere / "s"))
    a, b = synth_spec(c, seq_coord(), depth_coord()), synth_spec(d, seq_coord(), depth_coord())
    assert a.arm_id() == b.arm_id()
    assert cache.key_for(c, depth_coord()) == cache.key_for(d, depth_coord())
    plain = dataclasses.replace(c, source=None, source_files={}, files={})
    moved = dataclasses.replace(d, source=None, source_files={}, files={})
    assert synth_spec(plain, seq_coord()).arm_id() != synth_spec(moved, seq_coord()).arm_id()   # path form
    other = dataclasses.replace(c, files={**c.files, next(iter(c.files)): "sha256:" + "0" * 64})
    assert synth_spec(other, seq_coord()).arm_id() != a.arm_id()
    assert Spec.from_json(a.to_json()) == a


def test_build_refuses_bytes_that_differ_from_files(tmp_path, hub, cache_dir):
    c = hub_repo(tmp_path, hub)
    k = next(k for k in sorted(c.files) if k.startswith("pack/"))
    with pytest.raises(ComponentError) as e:
        cache.build(dataclasses.replace(c, files={**c.files, k: "sha256:" + "0" * 64}), depth_coord())
    assert e.value.code == "DATA_MISMATCH"


def test_materialise_fetches_or_builds_and_verifies(tmp_path, hub, monkeypatch):
    c = hub_repo(tmp_path, hub)
    assert data.materialise(c) is c                                  # local bytes already match
    gone = dataclasses.replace(c, pack=str(tmp_path / "absent"), structure=str(tmp_path / "absent"))
    m = data.materialise(gone, root=str(tmp_path / "data"))
    assert data.matches(m) and m.pack.endswith("pack") and synth_spec(m, seq_coord()).arm_id() == \
        synth_spec(c, seq_coord()).arm_id()
    no_source = dataclasses.replace(gone, source=None)
    with pytest.raises(ComponentError) as e:
        data.materialise(no_source)
    assert e.value.code == "DATA_MISMATCH"


def test_export_v2_and_reproduce_from_the_hub(tmp_path, hub, cache_dir):
    from imprinter.agent.api import Accepted, Harness
    from imprinter.campaign import Campaign
    from tests.test_api_propose import proposal
    from tests.test_score_run import fake_logs
    from tests.refs import GEOM, SCHED
    c = hub_repo(tmp_path, hub)
    camp = Campaign("synth", str(tmp_path / "runs"), c, GEOM, SCHED, 100.0, 0.01, (0, 1, 2),
                    {"declared": 0.01}, data_source=c.source)
    p = tmp_path / "campaign.json"
    p.write_text(camp.to_json())
    h = Harness(Campaign.load(str(p)))
    out = h.propose(proposal({"seq": synth_spec(c, seq_coord()),
                              "depth": synth_spec(c, seq_coord(), depth_coord())}, seeds=(0, 1, 2)))
    assert isinstance(out, Accepted), out
    fake_logs(h, out.family_id, {"seq": 3.0, "depth": 2.9})
    d = share.export(str(p), out.family_id)
    assert d["imprinter"]["file_version"] == 2 and d["data"]["source"] == c.source
    assert d["data"]["files"] == c.source_files and d["data"]["materialised"] == c.files
    assert str(tmp_path) not in json.dumps(d["experiment"])          # no local path travels
    f = tmp_path / "run.json"
    f.write_text(json.dumps(d))
    shutil.rmtree(tmp_path / "src")                                   # the local bytes are gone
    rep = share.reproduce(str(f), root=str(tmp_path / "repro"), through="builds")
    assert rep["reproduced"] is True and list(rep["stages"]) == ["code", "data", "builds"], rep
    assert any(call["revision"] == SHA for call in hub.calls)


def test_cli_fetch_prints_the_verified_pack(tmp_path, hub, capsys):
    from imprinter.cli import main
    c = hub_repo(tmp_path, hub)
    gone = dataclasses.replace(c, pack=str(tmp_path / "absent"), structure=str(tmp_path / "absent"))
    p = tmp_path / "spec.json"
    p.write_text(synth_spec(gone, seq_coord()).to_json())
    assert main(["fetch", str(p), "--root", str(tmp_path / "data")]) == 0
    out = capsys.readouterr().out.strip()
    assert data.matches(dataclasses.replace(c, pack=out, structure=os.path.join(
        os.path.dirname(out), "structure")))
    p.write_text(synth_spec(dataclasses.replace(gone, source=None), seq_coord()).to_json())
    assert main(["fetch", str(p)]) == 1 and "DATA_MISMATCH" in capsys.readouterr().err


# ---------------------------------------------------------------------- fix round 1
def _propose_and_finish(tmp_path, c, data_source="private"):
    from imprinter.agent.api import Accepted, Harness
    from imprinter.campaign import Campaign
    from tests.conftest import purge_local_modules
    from tests.refs import GEOM, SCHED
    from tests.test_api_propose import proposal
    from tests.test_score_run import fake_logs
    camp = Campaign("synth", str(tmp_path / "runs"), c, GEOM, SCHED, 100.0, 0.01, (0, 1, 2),
                    {"declared": 0.01}, data_source=data_source)
    p = tmp_path / "campaign.json"
    p.write_text(camp.to_json())
    h = Harness(Campaign.load(str(p)))
    out = h.propose(proposal({"seq": synth_spec(c, seq_coord()),
                              "depth": synth_spec(c, seq_coord(), depth_coord())}, seeds=(0, 1, 2)))
    assert isinstance(out, Accepted), out
    fake_logs(h, out.family_id, {"seq": 3.0, "depth": 2.9})
    purge_local_modules()
    return str(p), out.family_id


def test_private_content_addressed_corpus_round_trips(tmp_path, cache_dir):
    c0 = make_synthetic(tmp_path / "src")
    c = dataclasses.replace(c0, files=share.data_files(c0))
    path, fid = _propose_and_finish(tmp_path, c)
    d = share.export(path, fid)
    assert d["data"]["source"] == "private" and "materialised" not in d["data"]
    f = tmp_path / "run.json"
    f.write_text(json.dumps(d))
    rep = share.reproduce(str(f), root=str(tmp_path / "repro"), through="builds")
    assert rep["reproduced"] is True and rep["stages"]["data"] == "ok", rep


def test_paths_cannot_escape(tmp_path, hub):
    for bad in (f"hf://datasets/a/b@{SHA}/../x", f"hf://datasets/a/b@{SHA}/./x",
                f"hf://datasets/a/b@{SHA}//abs", f"hf://datasets/a/b@{SHA}/a\\b"):
        with pytest.raises(ComponentError) as e:
            data.parse_source(bad)
        assert e.value.code == "DATA_SOURCE", bad
    for k in ("../x", "/abs", "pack/../x", "pack/./x", "a\\b", ""):
        with pytest.raises(ComponentError) as e:
            data.fetch_hf(f"hf://datasets/org/synth@{SHA}", {k: "sha256:" + "0" * 64})
        assert e.value.code == "DATA_SOURCE", k
    assert hub.calls == []                                          # refused before any download
    c = hub_repo(tmp_path, hub)

    def codes(corpus):
        return {f.code for f in synth_spec(corpus, seq_coord()).validate() if f.level == "error"}
    assert "DATA_SOURCE" not in codes(c)
    for k in ("pack/../x", "../x", "/abs", "other/x.npy", "pack/sub/x.npy", "pack/"):
        assert "DATA_SOURCE" in codes(dataclasses.replace(c, files={**c.files, k: "sha256:0"})), k
    assert "DATA_SOURCE" in codes(dataclasses.replace(c, source_files={**c.source_files,
                                                                       "../x": "sha256:0"}))


def _builder_corpus(tmp_path, hub):
    """A corpus whose format has a builder: the repo holds pack/, the builder copies it flat."""
    c0 = make_synthetic(tmp_path / "src")
    repo = tmp_path / "repo"
    shutil.copytree(c0.pack, repo / "pack")
    uri = hub.publish("org/built", SHA, str(repo))
    flat = dataclasses.replace(c0, structure=c0.pack)
    src_files = {k: v for k, v in share.data_files(flat).items()}
    return dataclasses.replace(flat, pack=str(tmp_path / "absent"), structure=str(tmp_path / "absent"),
                               source=uri, source_files=src_files, files=dict(src_files))


def _with_builder(monkeypatch, build):
    import types
    from imprinter import resolve
    monkeypatch.setattr(resolve, "format_of",
                        lambda corpus: types.SimpleNamespace(obj=types.SimpleNamespace(build=build)))


def _copy_pack(src, out):
    shutil.copytree(os.path.join(src, "pack"), out)


def test_builder_verifies_before_installing_and_never_deletes_a_matching_pack(tmp_path, hub,
                                                                               monkeypatch):
    c = _builder_corpus(tmp_path, hub)
    root = tmp_path / "data"

    def bad(src, out, *, source):
        _copy_pack(src, out)
        with open(os.path.join(out, "tokens.npy"), "ab") as f:
            f.write(b"x")
    _with_builder(monkeypatch, bad)
    with pytest.raises(ComponentError) as e:
        data.materialise(c, root=str(root))
    assert e.value.code == "DATA_MISMATCH"
    assert not root.exists() or os.listdir(root) == []              # nothing installed, no temp left
    target = root / data.data_id(c.files)[:16]

    def racing(src, out, *, source):                               # another process installs first
        _copy_pack(src, out)
        _copy_pack(src, str(target))
    _with_builder(monkeypatch, racing)
    m = data.materialise(c, root=str(root))
    assert m.pack == str(target) and data.matches(m) and os.listdir(root) == [target.name]
    inode = os.stat(target / "tokens.npy").st_ino
    n = len(hub.calls)

    def never(src, out, *, source):
        raise AssertionError("a matching pack is reused, not rebuilt")
    _with_builder(monkeypatch, never)
    assert data.materialise(c, root=str(root)).pack == str(target) and len(hub.calls) == n
    assert os.stat(target / "tokens.npy").st_ino == inode


def test_a_campaign_accepts_the_same_bytes_elsewhere(tmp_path, hub):
    from imprinter.campaign import Campaign
    from tests.refs import GEOM, SCHED
    c = hub_repo(tmp_path, hub)
    elsewhere = tmp_path / "copy"
    shutil.copytree(c.pack, elsewhere / "p")
    shutil.copytree(c.structure, elsewhere / "s")
    d = dataclasses.replace(c, pack=str(elsewhere / "p"), structure=str(elsewhere / "s"))
    camp = Campaign("synth", str(tmp_path / "runs"), c, GEOM, SCHED, 100.0, 0.01, (0, 1, 2),
                    {"declared": 0.01})
    assert camp.check_arm(synth_spec(d, seq_coord())) == []
    other = dataclasses.replace(d, files={**d.files, next(iter(d.files)): "sha256:" + "0" * 64})
    assert camp.check_arm(synth_spec(other, seq_coord()))
    plain = dataclasses.replace(c, source=None, source_files={}, files={})
    moved = dataclasses.replace(d, source=None, source_files={}, files={})
    assert dataclasses.replace(camp, corpus=plain).check_arm(synth_spec(moved, seq_coord()))


def test_pack_refuses_bytes_edited_after_build(tmp_path, cache_dir):
    from imprinter.pack import ImprintedPack
    c0 = make_synthetic(tmp_path / "src")
    c = dataclasses.replace(c0, files=share.data_files(c0))
    spec = synth_spec(c, seq_coord())
    cache.build(c, seq_coord())
    ImprintedPack.for_spec(spec)
    with open(os.path.join(c.pack, "tokens.npy"), "r+b") as f:
        f.seek(-1, os.SEEK_END)
        b = f.read(1)
        f.seek(-1, os.SEEK_END)
        f.write(bytes([b[0] ^ 1]))
    with pytest.raises(ComponentError) as e:
        ImprintedPack.for_spec(spec)
    assert e.value.code == "DATA_MISMATCH"


def test_missing_hub_library_says_how_to_install(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(ComponentError) as e:
        data.fetch_hf(f"hf://datasets/a/b@{SHA}", {"pack/x.npy": "sha256:" + "0" * 64})
    assert e.value.code == "DATA_SOURCE" and "imprinter[hub]" in str(e.value)


def test_corpus_is_hashable_without_moving_ids_or_equality(tmp_path, hub):
    c = hub_repo(tmp_path, hub)
    assert hash(c) == hash(dataclasses.replace(c)) and c == dataclasses.replace(c)
    assert c != dataclasses.replace(c, files={})
    assert len({c, dataclasses.replace(c)}) == 1


def test_patterns_are_escaped_and_files_are_copied_out_of_the_snapshot(tmp_path, hub):
    c0 = make_synthetic(tmp_path / "src")
    (tmp_path / "src" / "pack" / "w[1].json").write_text("{}")
    (tmp_path / "src" / "pack" / "w1.json").write_text('{"decoy": 1}')
    repo = tmp_path / "repo"
    shutil.copytree(c0.pack, repo / "pack")
    shutil.copytree(c0.structure, repo / "structure")
    uri = hub.publish("org/glob", SHA, str(repo))
    files = share.data_files(c0)
    want = {k: v for k, v in files.items() if k != "pack/w1.json"}
    # unescaped, the pattern pack/w[1].json selects pack/w1.json and misses the file itself
    root = data.fetch_hf(uri, {"pack/w[1].json": want["pack/w[1].json"]})
    assert hub.calls[-1]["allow_patterns"] == ["pack/w[[]1].json"]
    assert not os.path.exists(os.path.join(root, "pack", "w1.json"))
    c = dataclasses.replace(c0, pack=str(tmp_path / "absent"), structure=str(tmp_path / "absent"),
                            source=uri, source_files=dict(files), files=dict(files))
    m = data.materialise(c, root=str(tmp_path / "data"))
    assert m.pack.startswith(str(tmp_path / "data")) and "_snapshots" not in m.pack
    assert data.matches(m)


# ---------------------------------------------------------------------- fix round 2
def test_hub_style_snapshot_installs_regular_files(tmp_path, monkeypatch):
    import stat
    from imprinter.resolve import file_sha256
    h = FakeHub(tmp_path / "hub", hub_style=True)
    monkeypatch.setattr(data, "_snapshot_download", h.snapshot_download)
    c = hub_repo(tmp_path, h)
    root = data.fetch_hf(c.source, c.source_files)
    assert all(os.path.islink(os.path.join(root, k)) for k in c.source_files)   # like the Hub
    gone = dataclasses.replace(c, pack=str(tmp_path / "absent"), structure=str(tmp_path / "absent"))
    m = data.materialise(gone, root=str(tmp_path / "data"))         # same filesystem as the hub
    assert data.matches(m)
    out = os.path.dirname(m.pack)
    for k, want in c.files.items():
        p = os.path.join(out, k)
        assert not os.path.islink(p) and stat.S_ISREG(os.lstat(p).st_mode), k
        assert "sha256:" + file_sha256(p) == want
    assert stat.S_IMODE(os.stat(out).st_mode) == 0o755


def test_a_failed_copy_leaves_no_temp_dir(tmp_path, hub, monkeypatch):
    c = hub_repo(tmp_path, hub)
    gone = dataclasses.replace(c, pack=str(tmp_path / "absent"), structure=str(tmp_path / "absent"))
    calls = []

    def boom(src, dst):
        calls.append(dst)
        if len(calls) > 1:
            raise OSError("disk full")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
    monkeypatch.setattr(data, "_link_or_copy", boom)
    root = tmp_path / "data"
    with pytest.raises(OSError):
        data.materialise(gone, root=str(root))
    assert os.listdir(root) == []


def test_repo_segments_are_plain_names():
    for bad in ("..", ".", "-a", "a b", "a%2e"):
        for src in (f"hf://datasets/{bad}/b@{SHA}", f"hf://datasets/a/{bad}@{SHA}"):
            with pytest.raises(ComponentError) as e:
                data.parse_source(src)
            assert e.value.code == "DATA_SOURCE", src
    assert data.parse_source(f"hf://datasets/cctien/protein_backbone_cath_4.2@{SHA}")[0] == \
        "cctien/protein_backbone_cath_4.2"


# ---------------------------------------------------------------------- Task 19 follow-up
def test_a_builder_sees_only_the_verified_files(tmp_path, hub, monkeypatch):
    """A snapshot can hold files an earlier, broader download left behind; a builder that globs its
    source root must never read them."""
    c = _builder_corpus(tmp_path, hub)
    real = hub.snapshot_download

    def leaky(repo_id, **kw):
        snap = real(repo_id, **kw)
        with open(os.path.join(snap, "pack", "stray.parquet"), "w") as f:
            f.write("unverified")
        return snap
    monkeypatch.setattr(data, "_snapshot_download", leaky)
    seen = []

    def build(src, out, *, source):
        seen.extend(sorted(os.path.relpath(os.path.join(d, n), src)
                           for d, _, ns in os.walk(src) for n in ns))
        _copy_pack(src, out)
    _with_builder(monkeypatch, build)
    m = data.materialise(c, root=str(tmp_path / "data"))
    assert data.matches(m) and seen == sorted(c.source_files)
    assert os.listdir(tmp_path / "data") == [os.path.basename(m.pack)]     # staging removed


def test_stale_staging_directories_are_swept(tmp_path, hub, monkeypatch):
    """A build killed outright leaves its staging directory behind; nothing swept them."""
    import time
    c = _builder_corpus(tmp_path, hub)
    root = tmp_path / "data"
    root.mkdir()
    old, fresh = root / "abc123.src", root / "def456.tmp"
    for d in (old, fresh):
        d.mkdir()
        (d / "x").write_text("x")
    os.utime(old, (time.time() - 7200, time.time() - 7200))      # two hours old
    _with_builder(monkeypatch, lambda src, out, *, source: _copy_pack(src, out))
    data.materialise(c, root=str(root))
    assert not old.exists(), "a stale staging directory was left behind"
    assert fresh.exists(), "a staging directory from a live build must not be swept"
