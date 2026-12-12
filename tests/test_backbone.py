"""The backbone is a component: the bundled nanoGPT through the one build path (bit-identical),
an outside backbone that trains, hashing only when set, and the refusals."""
import dataclasses
import json

import pytest
import torch

from imprinter import api, model as M, resolve
from imprinter.api import ComponentError
from imprinter.model import ImprintedGPT, build
from imprinter.spec import Spec
from imprinter.verbs.train import train
from tests.refs import depth_coord, make_synthetic, seq_coord, synth_spec


@pytest.fixture
def tests_is_a_distribution(monkeypatch):
    """The repo's tests package is not an installed distribution, and module: references must
    belong to one (Task 16); pretend it is, as test_embed does for tests.outside_injections."""
    monkeypatch.setattr(resolve, "distribution_of", lambda m: ("tests", "0"))
    monkeypatch.setattr(resolve, "_in_distribution", lambda mod, dist: True)


def test_the_default_is_the_old_model_bit_for_bit(tmp_path):
    spec = synth_spec(make_synthetic(tmp_path), seq_coord(), depth_coord())
    assert spec.backbone is None and resolve.backbone_of(spec).ref == "imprinter.model:gpt"
    torch.manual_seed(0)
    a = build(spec).state_dict()
    torch.manual_seed(0)
    b = ImprintedGPT(spec).state_dict()
    assert list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)
    assert api.meta(M.gpt) == {"api": 1, "role": "backbone", "version": 1, "mode": "causal",
                               "heads": ("next_token",)}


def test_naming_the_bundled_backbone_is_leaving_it_unset(tmp_path):
    spec = synth_spec(make_synthetic(tmp_path), seq_coord())
    named = dataclasses.replace(spec, backbone="imprinter.model:gpt")
    assert named.backbone is None and named == spec and named.arm_id() == spec.arm_id()
    assert Spec.from_dict(dict(json.loads(spec.to_json()), backbone="imprinter.model:gpt")) == spec


def test_a_single_head_given_as_a_string_is_one_head():
    @api.backbone(api=1, version=1, heads="next_token")
    def b(spec, imprint, **_):
        return None
    assert api.meta(b)["heads"] == ("next_token",)


def test_backbone_is_hashed_only_when_set(tmp_path):
    spec = synth_spec(make_synthetic(tmp_path), seq_coord())
    other = dataclasses.replace(spec, backbone="tests.backbones:tiny")
    assert other.arm_id() != spec.arm_id() and Spec.from_json(other.to_json()) == other
    assert json.loads(spec.to_json()).get("backbone") is None


def test_an_outside_backbone_trains_and_routes_every_hook(tmp_path, monkeypatch, tests_is_a_distribution):
    seen = []
    for hook in ("rotate", "embed_sum", "attn_bias"):
        real = getattr(M.Imprint, hook)
        monkeypatch.setattr(M.Imprint, hook, lambda self, *a, _r=real, _h=hook, **k: (seen.append(_h), _r(self, *a, **k))[1])
    spec = dataclasses.replace(synth_spec(make_synthetic(tmp_path), seq_coord()), backbone="tests.backbones:tiny")
    assert resolve.problems(spec) == []
    from imprinter.verbs.build import build as build_arm
    assert not [f for f in build_arm(spec) if f.level == "error"]
    out = tmp_path / "run"
    train(spec, seed=0, out_dir=str(out), device="cpu")
    head = json.loads(open(out / "train.jsonl").readline())["header"]
    assert head["backbone"] == "tests.backbones:tiny" and (head["device"], head["precision"]) == ("cpu", "fp32")
    assert {"rotate", "embed_sum", "attn_bias"} <= set(seen)
    assert type(build(spec)).__name__ == "Tiny"


def test_backbone_refusals(tmp_path, tests_is_a_distribution):
    spec = synth_spec(make_synthetic(tmp_path), seq_coord())
    with pytest.raises(ComponentError) as e:
        build(dataclasses.replace(spec, backbone="tests.backbones:loose"))
    assert "holds the imprint" in e.value.message
    with pytest.raises(ComponentError) as e:
        resolve.backbone_of(dataclasses.replace(spec, backbone="tests.backbones:encoder"))
    assert e.value.code == "COMPONENT_API"
    assert [c for c, _ in resolve.problems(dataclasses.replace(spec, backbone="imprinter.stats.paired:paired_t"))] \
        == ["COMPONENT_UNRESOLVED"]                                   # a statistic is not a backbone


def test_only_allowed_backbones_are_proposed(tmp_path, cache_dir):
    from imprinter.agent.api import Refusal, Refused
    from tests.test_api_propose import harness, proposal
    h, corpus = harness(tmp_path)
    assert h.campaign.allowed_backbones == ("imprinter.model:gpt",)
    arms = {"seq": synth_spec(corpus, seq_coord()),
            "tiny": dataclasses.replace(synth_spec(corpus, seq_coord(), depth_coord()), backbone="tests.backbones:tiny")}
    out = h.propose(proposal(arms))
    assert isinstance(out, Refused) and Refusal.BACKBONE_NOT_ALLOWED in {r for r, _ in out.reasons}
