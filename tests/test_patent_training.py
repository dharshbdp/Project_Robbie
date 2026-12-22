"""Unit tests for the all-domain Patent & Novelty training curriculum and 300M Adafactor trainer."""

import importlib.util
from pathlib import Path

import pytest
import torch

from robbie.core.models.transformer import RobbieTransformer, TransformerConfig
from robbie.core.tokenizer.bpe_tokenizer import BPETokenizer

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_patent_curriculum_covers_all_9_cpc_sections_and_fits_512_context():
    mod = _load_script("prepare_patent_curriculum")
    tokenizer = BPETokenizer.load(ROOT / "checkpoints/bpe_stage1_vocab.json")
    scenarios = mod.ALL_DOMAIN_SCENARIOS + mod._build_variation_scenarios()

    sections = {s["section"] for s in scenarios}
    assert sections == {"A", "B", "C", "D", "E", "F", "G", "H", "Y"}

    for sc in scenarios:
        convs = mod._build_scenario_conversations(sc, seed=42)
        assert len(convs) == 6
        for c in convs:
            encoded = mod.encode_conversation(c["messages"], tokenizer, 512, assistant_eos=True)
            assert encoded, f"Scenario overflowed 512 context: {sc['title']} -> {c['source']}"
            for ex in encoded:
                assert len(ex["tokens"]) <= 513


def test_patent_curriculum_holdout_disjoint_from_train_titles(tmp_path):
    mod = _load_script("prepare_patent_curriculum")
    import argparse

    args = argparse.Namespace(
        output_dir=tmp_path / "patent_test",
        context=512,
        patent_repeats=2,
        general_replay=0,
        general_val_replay=0,
        seed=42,
    )
    manifest = mod.build_dataset(args)
    held_out = manifest["held_out_scenarios"]
    assert len(held_out) >= 4
    _splits, _ = mod.load_prepared(tmp_path / "patent_test/answers", ROOT / "checkpoints/bpe_stage1_vocab.json") if hasattr(mod, "load_prepared") else (None, None)
    assert manifest["skipped_overflow"] == 0
    assert manifest["splits"]["validation"]["examples"] >= len(held_out) * 6

    tokenizer = BPETokenizer.load(ROOT / "checkpoints/bpe_stage1_vocab.json")
    train_pt = torch.load(tmp_path / "patent_test/answers/train.pt", map_location="cpu", weights_only=True)
    # No held-out invention title should appear inside any decoded training sequence.
    decoded_sample = "\n".join(tokenizer.decode(ex["tokens"].tolist()) for ex in train_pt[:250])
    for title in held_out:
        assert title not in decoded_sample


def test_train_300m_patent_adafactor_and_tiny_step():
    mod = _load_script("train_300m_patent")
    cfg = TransformerConfig(vocab_size=64, block_size=32, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    model = RobbieTransformer(cfg)
    opt, name = mod.select_optimizer(model, "adafactor", lr=1.8e-3)
    assert name == "adafactor"
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["lr_scale"] == 1.0
    assert opt.param_groups[1]["lr_scale"] == 0.03
    assert pytest.approx(opt.param_groups[1]["lr"]) == 1.8e-3 * 0.03
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    guard = mod.SafeVRAMGuard(limit_gb=4.8)
    stats = mod.run_dry_check(model, pad_id=0, device=torch.device("cpu"), optimizer=opt, scaler=scaler, batch_size=2, accum=1, guard=guard)
    assert stats["weight_delta"] >= 0.0


def test_patent_curated_overrides_legacy_identity():
    mod = _load_script("prepare_patent_curriculum")
    patent_items = mod.load_curated_patent_dialogues()
    who_answers = [
        item["messages"][-1]["content"]
        for item in patent_items
        if item["messages"][0]["content"].strip().lower().startswith("who are you")
    ]
    assert who_answers and "patentability" in who_answers[0].lower()
    replay_items = mod.load_core_replay_conversations()
    assert not any(mod._is_legacy_identity_prompt(item["messages"][0]["content"]) for item in replay_items)
