"""An outside injection from a campaign's components/: resolved, kind- and hook-checked, built
into the model without disturbing the block stack, trained through; a component that imports
harness internals is refused; jobs carry the component root."""
import dataclasses
import json
import subprocess

import torch

from imprinter import resolve
from imprinter.agent import api as agent_api
from imprinter.agent.api import Harness
from imprinter.model import ImprintedGPT
from imprinter.pack import ImprintedPack
from imprinter.spec import ComponentAllocation, Kind, Site
from imprinter.verbs.build import build
from tests.refs import depth_coord, make_synthetic, seq_coord, synth_spec
from tests.test_api_propose import harness, proposal

SCALE = '''
import torch
import torch.nn as nn
from imprinter import api


@api.injection(api=1, version=1, hook="embed", kinds=[api.Kind.METRIC])
class Scale(nn.Module):
    def __init__(self, geometry, coords):
        super().__init__()
        self.coords = list(coords)
        self.w = nn.Parameter(torch.zeros(geometry.n_embd))

    def embed(self, pos, t):
        out = 0
        for c in self.coords:
            v = pos[c.name][:, :t].float().clamp(min=0)
            out = out + v[..., None] * self.w * float(c.allocation.args.get("gain", 1.0))
        return out
'''


def comp(tmp_path, monkeypatch, src=SCALE, name="scale.py"):
    d = tmp_path / "components"
    d.mkdir(exist_ok=True)
    (d / name).write_text(src)
    monkeypatch.setenv("IMPRINTER_COMPONENTS", str(tmp_path))
    return resolve.canonical(f"file:components/{name}:Scale")


def custom(ref, **kw):
    return dataclasses.replace(depth_coord(), site=kw.pop("site", Site.EMBED),
                               allocation=ComponentAllocation({"gain": 2.0}), inject=ref, **kw)


def errors(spec):
    return {f.code for f in build(spec) if f.level == "error"}


def test_outside_injection_trains(tmp_path, cache_dir, monkeypatch):
    ref = comp(tmp_path, monkeypatch)
    corpus = make_synthetic(tmp_path / "d")
    spec = synth_spec(corpus, seq_coord(), custom(ref))
    assert not errors(spec)
    build(synth_spec(corpus, seq_coord()))
    torch.manual_seed(0)
    m = ImprintedGPT(spec)
    torch.manual_seed(0)
    base = ImprintedGPT(synth_spec(corpus, seq_coord()))
    assert all(torch.equal(v, m.state_dict()[k]) for k, v in base.state_dict().items())
    x, y, pos, _, _ = ImprintedPack.for_spec(spec).get_batch_records([0, 1], torch.device("cpu"))
    _, loss = m(x, y, pos=pos)
    loss.backward()
    assert m.imprint.custom[0].w.grad.abs().sum() > 0 and m.imprint.report().embed_params == 32


def test_kind_and_hook_mismatches_refuse(tmp_path, cache_dir, monkeypatch):
    ref = comp(tmp_path, monkeypatch)
    corpus = make_synthetic(tmp_path / "d")
    assert "COMPONENT_ARGS" in errors(synth_spec(corpus, seq_coord(), custom(ref, kind=Kind.ORDINAL)))
    assert "COMPONENT_ARGS" in errors(synth_spec(corpus, seq_coord(), custom(ref, site=Site.ROTARY)))


def test_component_importing_internals_is_refused(tmp_path, cache_dir, monkeypatch):
    ref = comp(tmp_path, monkeypatch, src="from imprinter.cache import build\n" + SCALE, name="sneaky.py")
    spec = synth_spec(make_synthetic(tmp_path / "d"), seq_coord(), custom(ref))
    assert "COMPONENT_UNRESOLVED" in errors(spec)


def test_jobs_carry_the_component_root(tmp_path, cache_dir, monkeypatch):
    h0, corpus = harness(tmp_path)
    h = Harness(dataclasses.replace(h0.campaign, dir=str(tmp_path)))
    out = h.propose(proposal({"seq": synth_spec(corpus, seq_coord()),
                              "depth": synth_spec(corpus, seq_coord(), depth_coord())}))
    monkeypatch.setattr(Harness, "_ensure_queue", lambda self: None)
    h.run(out.family_id)
    jobs = json.load(open(f"{h.root}/jobs.json"))
    assert all(f"--components {tmp_path}" in j["cmd"] for j in jobs)


def test_component_root_is_shell_quoted(tmp_path, cache_dir, monkeypatch):
    h0, corpus = harness(tmp_path)
    weird = tmp_path / "my camp; touch pwned"
    weird.mkdir()
    h = Harness(dataclasses.replace(h0.campaign, dir=str(weird)))
    out = h.propose(proposal({"seq": synth_spec(corpus, seq_coord()),
                              "depth": synth_spec(corpus, seq_coord(), depth_coord())}))
    monkeypatch.setattr(Harness, "_ensure_queue", lambda self: None)
    h.run(out.family_id)
    jobs = json.load(open(f"{h.root}/jobs.json"))
    import shlex
    for j in jobs:
        argv = shlex.split(j["cmd"])
        assert argv[argv.index("--components") + 1] == str(weird)
