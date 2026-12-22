"""Unit tests for CausalSelfAttention, TransformerBlock, and RobbieTransformer."""

import pytest
import torch
import tempfile
from pathlib import Path

from robbie.core.models.attention import CausalSelfAttention
from robbie.core.models.transformer_block import TransformerBlock, MLP
from robbie.core.models.transformer import RobbieTransformer, TransformerConfig
from robbie.core.training.trainer import Trainer, TrainingConfig
from robbie.core.tokenizer import TextDataset


class TestAttention:
    """Test suite for CausalSelfAttention."""

    def test_attention_shapes(self):
        attn = CausalSelfAttention(n_embd=64, n_head=4, block_size=16)
        x = torch.randn(2, 8, 64)  # (Batch=2, Seq=8, Emb=64)
        out = attn(x)
        assert out.shape == (2, 8, 64)

    def test_causal_mask_structure(self):
        attn = CausalSelfAttention(n_embd=32, n_head=2, block_size=8)
        mask = attn.bias.squeeze()
        # Verify lower triangular: diagonal and below is 1, above diagonal is 0
        assert torch.all(torch.tril(mask) == mask)
        assert mask[0, 1] == 0.0
        assert mask[1, 0] == 1.0


class TestTransformerBlock:
    """Test suite for TransformerBlock."""

    def test_block_shape_and_residual(self):
        block = TransformerBlock(n_embd=64, n_head=4, block_size=16)
        x = torch.randn(2, 8, 64)
        out = block(x)
        assert out.shape == (2, 8, 64)


class TestRobbieTransformer:
    """Test suite for full RobbieTransformer architecture."""

    def test_transformer_forward_pass(self):
        config = TransformerConfig(
            vocab_size=50,
            block_size=16,
            n_layer=2,
            n_head=2,
            n_embd=32,
            dropout=0.1,
        )
        model = RobbieTransformer(config)

        x = torch.randint(0, config.vocab_size, (2, 8))
        logits, loss = model(x)

        assert logits.shape == (2, 8, config.vocab_size)
        assert loss is None

    def test_transformer_loss_computation(self):
        config = TransformerConfig(
            vocab_size=50,
            block_size=16,
            n_layer=2,
            n_head=2,
            n_embd=32,
        )
        model = RobbieTransformer(config)

        x = torch.randint(0, config.vocab_size, (2, 8))
        y = torch.randint(0, config.vocab_size, (2, 8))
        logits, loss = model(x, targets=y)

        assert loss is not None
        assert loss.item() > 0.0

    def test_transformer_generation(self):
        config = TransformerConfig(
            vocab_size=40,
            block_size=16,
            n_layer=2,
            n_head=2,
            n_embd=32,
        )
        model = RobbieTransformer(config)

        prompt = torch.tensor([[1, 2, 3]])
        out = model.generate(prompt, max_new_tokens=5, temperature=0.8, top_k=20)
        assert out.shape == (1, 8)  # 3 initial tokens + 5 generated tokens

    def test_transformer_training_and_checkpoint(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            tmp_path = Path(tmp_dir)
            tokens = [1, 2, 3, 4] * 40
            dataset = TextDataset(tokens, seq_len=8)

            config = TransformerConfig(
                vocab_size=10,
                block_size=16,
                n_layer=2,
                n_head=2,
                n_embd=32,
            )
            model1 = RobbieTransformer(config)
            checkpoint_file = tmp_path / "transformer_test.pt"

            trainer = Trainer(
                model1,
                train_dataset=dataset,
                val_dataset=dataset,
                config=TrainingConfig(epochs=1, batch_size=4, checkpoint_dir=str(tmp_path), device="cpu"),
            )
            trainer.save_checkpoint(checkpoint_file, epoch=1, val_loss=1.0)
            assert checkpoint_file.exists()

            model2 = RobbieTransformer(config)
            Trainer.load_checkpoint(checkpoint_file, model2)

            model1.eval()
            model2.eval()
            test_input = torch.tensor([[1, 2, 3]])
            with torch.no_grad():
                out1, _ = model1(test_input)
                out2, _ = model2(test_input)

            assert torch.allclose(out1, out2)

    def test_early_stopping_and_best_checkpoint(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            tmp_path = Path(tmp_dir)
            tokens = [1, 2, 3, 4] * 30
            train_ds = TextDataset(tokens, seq_len=8)
            val_ds = TextDataset(tokens, seq_len=8)

            config = TransformerConfig(vocab_size=10, block_size=16, n_layer=1, n_head=1, n_embd=16)
            model = RobbieTransformer(config)

            train_cfg = TrainingConfig(
                epochs=10,
                batch_size=4,
                checkpoint_dir=str(tmp_path),
                best_model_name="best_custom.pt",
                early_stopping_patience=2,
                device="cpu",
            )
            trainer = Trainer(model, train_ds, val_ds, train_cfg)
            history = trainer.fit()

            assert (tmp_path / "best_custom.pt").exists()
            assert (tmp_path / "latest_model.pt").exists()
            assert "best_epoch" in history
            assert "best_val_loss" in history

    def test_checkpoint_metadata_and_reproducible_generation(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            tmp_path = Path(tmp_dir)
            config = TransformerConfig(vocab_size=20, block_size=16, n_layer=2, n_head=2, n_embd=32)
            model_orig = RobbieTransformer(config)
            ckpt_path = tmp_path / "test_repro.pt"

            trainer = Trainer(
                model_orig,
                train_dataset=None,
                val_dataset=None,
                config=TrainingConfig(checkpoint_dir=str(tmp_path), device="cpu"),
            )
            trainer.save_checkpoint(ckpt_path, epoch=7, val_loss=1.4713)

            # Load into fresh model
            model_loaded = RobbieTransformer(config)
            metadata = Trainer.load_checkpoint(ckpt_path, model_loaded)

            assert metadata["epoch"] == 7
            assert abs(metadata["val_loss"] - 1.4713) < 1e-4

            # Verify identical outputs and reproducible generation
            model_orig.eval()
            model_loaded.eval()
            inp = torch.tensor([[5, 6, 7]])

            torch.manual_seed(99)
            gen1 = model_orig.generate(inp, max_new_tokens=6, temperature=0.8, top_k=5)

            torch.manual_seed(99)
            gen2 = model_loaded.generate(inp, max_new_tokens=6, temperature=0.8, top_k=5)

            assert torch.equal(gen1, gen2)

    def test_cosine_schedule_with_warmup(self):
        from robbie.core.training.trainer import get_cosine_schedule_with_warmup
        model = torch.nn.Linear(10, 10)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=10,
            num_training_steps=100,
            min_lr_ratio=0.1,
        )

        lrs = []
        for _ in range(100):
            lrs.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            scheduler.step()

        # Check warmup starts low and peaks around step 10
        assert lrs[0] < lrs[9]
        assert abs(lrs[10] - 1e-3) < 1e-5
        # Check decay drops towards min_lr (1e-4)
        assert lrs[-1] < lrs[10]
        assert abs(lrs[-1] - 1e-4) < 1e-4

    def test_trainer_with_cosine_scheduler_and_perplexity(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            tmp_path = Path(tmp_dir)
            tokens = [1, 2, 3, 4] * 20
            dataset = TextDataset(tokens, seq_len=4)

            config = TransformerConfig(vocab_size=10, block_size=8, n_layer=1, n_head=1, n_embd=16)
            model = RobbieTransformer(config)

            train_cfg = TrainingConfig(
                epochs=2,
                batch_size=4,
                learning_rate=1e-3,
                use_cosine_lr=True,
                warmup_ratio=0.1,
                checkpoint_dir=str(tmp_path),
                device="cpu",
            )
            trainer = Trainer(model, dataset, dataset, train_cfg)
            history = trainer.fit()

            assert "val_perplexity" in history
            assert len(history["val_perplexity"]) == 2
            assert history["val_perplexity"][0] > 1.0
            assert "learning_rates" in history

    def test_transformer_generate_with_stop_token(self):
        config = TransformerConfig(vocab_size=10, block_size=16, n_layer=1, n_head=1, n_embd=16)
        model = RobbieTransformer(config)
        inp = torch.tensor([[1, 2, 3]])

        # Generate with stop_token_id that matches argmax or random
        out = model.generate(inp, max_new_tokens=10, stop_token_id=999)
        assert out.shape[1] == 13

        # Force a stop token
        first_gen = out[0, 3].item()
        out_stopped = model.generate(inp, max_new_tokens=10, stop_token_id=first_gen, temperature=0.0)
        assert out_stopped.shape[1] <= 13

    def test_robbie_25m_configuration_and_parameter_count(self):
        """Verify Robbie-25M architecture dimensions and ~25M-26M parameter scaling."""
        from robbie.main import MODEL_PRESETS
        preset = MODEL_PRESETS["25m"]
        assert preset["n_layer"] == 8
        assert preset["n_head"] == 8
        assert preset["n_embd"] == 512

        config = TransformerConfig(
            vocab_size=2048,
            block_size=128,
            n_layer=preset["n_layer"],
            n_head=preset["n_head"],
            n_embd=preset["n_embd"],
            dropout=0.1,
        )
        model = RobbieTransformer(config)
        param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

        # Robbie-25M has ~26.3M parameters (tied embedding head)
        assert 24_000_000 < param_count < 28_000_000, f"Unexpected param count: {param_count:,}"

        # Test forward pass with dummy batch
        x = torch.randint(0, 2048, (2, 16))
        logits, loss = model(x, targets=x)
        assert logits.shape == (2, 16, 2048)
        assert loss is not None
        assert loss.item() > 0.0

    def test_robbie_50m_configuration_and_parameter_count(self):
        """Verify Robbie-50M architecture dimensions and ~51M-52M parameter scaling."""
        from robbie.main import MODEL_PRESETS
        assert "50m" in MODEL_PRESETS
        preset = MODEL_PRESETS["50m"]
        assert preset["n_layer"] == 16
        assert preset["n_head"] == 8
        assert preset["n_embd"] == 512

        config = TransformerConfig(
            vocab_size=2048,
            block_size=384,
            n_layer=preset["n_layer"],
            n_head=preset["n_head"],
            n_embd=preset["n_embd"],
            dropout=0.05,
        )
        model = RobbieTransformer(config)
        param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

        # Robbie-50M has ~51.65M parameters (tied embedding head)
        assert 50_000_000 < param_count < 53_000_000, f"Unexpected param count: {param_count:,}"

        # Test forward pass with dummy batch
        x = torch.randint(0, 2048, (2, 16))
        logits, loss = model(x, targets=x)
        assert logits.shape == (2, 16, 2048)
        assert loss is not None
        assert loss.item() > 0.0

    def test_kv_cache_matches_uncached_forward_and_generate(self):
        """Verify KV-cached forward and generation match uncached outputs exactly."""
        torch.manual_seed(123)
        config = TransformerConfig(vocab_size=32, block_size=12, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
        model = RobbieTransformer(config)
        model.eval()

        # No extra cache parameters or buffers pollute saved state dicts
        state_keys = list(model.state_dict().keys())
        assert not any("cache" in key.lower() for key in state_keys)

        full_seq = torch.randint(0, config.vocab_size, (2, 9))
        with torch.no_grad():
            full_logits, _ = model(full_seq)

            # Prefill first 4 tokens, decode 1 token, then continue 4 tokens at once
            logits_p, _, kv = model(full_seq[:, :4], use_cache=True)
            logits_1, _, kv = model(full_seq[:, 4:5], past_kv=kv, use_cache=True)
            logits_rest, _, kv = model(full_seq[:, 5:], past_kv=kv, use_cache=True)

            cached_logits = torch.cat((logits_p, logits_1, logits_rest), dim=1)
            assert torch.allclose(full_logits, cached_logits, atol=1e-5)
            assert len(kv) == config.n_layer
            assert kv[0][0].shape == (2, config.n_head, 9, config.n_embd // config.n_head)

            # Validation errors for invalid cache length or overflow past block_size
            with pytest.raises(ValueError, match="KV cache entries"):
                model(full_seq[:, :1], past_kv=kv[:1], use_cache=True)
            with pytest.raises(ValueError, match="block size"):
                model(full_seq[:, :4], past_kv=kv, use_cache=True)

        # Greedy generation across the block_size sliding-window boundary
        prompt = torch.tensor([[1, 5, 9, 2]])
        gen_cached = model.generate(prompt, max_new_tokens=16, temperature=0.0, use_cache=True)
        gen_uncached = model.generate(prompt, max_new_tokens=16, temperature=0.0, use_cache=False)
        assert torch.equal(gen_cached, gen_uncached)

        # Greedy generation with repetition penalty
        gen_rep_cached = model.generate(
            prompt, max_new_tokens=14, temperature=0.0, repetition_penalty=1.2, use_cache=True
        )
        gen_rep_uncached = model.generate(
            prompt, max_new_tokens=14, temperature=0.0, repetition_penalty=1.2, use_cache=False
        )
        assert torch.equal(gen_rep_cached, gen_rep_uncached)

        # Prompt already longer than block_size
        long_prompt = torch.randint(0, config.vocab_size, (1, 15))
        assert torch.equal(
            model.generate(long_prompt, max_new_tokens=5, temperature=0.0, use_cache=True),
            model.generate(long_prompt, max_new_tokens=5, temperature=0.0, use_cache=False),
        )


