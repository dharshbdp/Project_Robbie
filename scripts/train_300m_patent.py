"""Hardware-safe Stage-2 Patent & Novelty SFT fine-tuning for Robbie-300M (6 GB VRAM target).

Uses PyTorch Adafactor (or 8-bit AdamW when bitsandbytes is present) with AMP FP16,
SafeVRAMGuard memory/thermal ceilings, dual patent+general validation tracking, and
atomic canonical checkpoint updates.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from torch import nn

from robbie.core.data.chat_data import collate_answers, load_prepared
from robbie.core.models.transformer import RobbieTransformer, TransformerConfig
from robbie.core.tokenizer.bpe_tokenizer import BPETokenizer

try:
    import bitsandbytes as bnb
    HAS_BNB = True
except ImportError:
    bnb = None
    HAS_BNB = False


class SafeVRAMGuard:
    """Enforce memory ceilings and periodic thermal cooldowns for workstation GPUs."""

    def __init__(self, limit_gb: float = 4.8, cooldown_every: int = 100, cooldown_sec: float = 10.0):
        self.limit_bytes = int(limit_gb * (1024 ** 3))
        self.cooldown_every = cooldown_every
        self.cooldown_sec = cooldown_sec
        self.limit_gb = limit_gb

    def check(self, step: int) -> None:
        if not torch.cuda.is_available():
            return
        alloc = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
        if alloc > self.limit_bytes or reserved > int(self.limit_bytes * 1.12):
            torch.cuda.empty_cache()
            alloc = torch.cuda.memory_allocated()
            if alloc > self.limit_bytes:
                raise RuntimeError(
                    f"[SafeVRAMGuard] Allocation ({alloc / 1024**3:.2f} GB) exceeded {self.limit_gb:.2f} GB limit at step {step}"
                )

    def cooldown_if_needed(self, step: int) -> None:
        if not torch.cuda.is_available():
            return
        if self.cooldown_every > 0 and step > 0 and step % self.cooldown_every == 0:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            print(
                f"  [Cooling Guard] Pausing {self.cooldown_sec:.0f}s at step {step} | "
                f"VRAM: {torch.cuda.memory_allocated() / 1024**3:.2f} GB alloc / "
                f"{torch.cuda.memory_reserved() / 1024**3:.2f} GB res",
                flush=True,
            )
            time.sleep(self.cooldown_sec)


def select_optimizer(model: nn.Module, mode: str, lr: float, weight_decay: float = 0.01):
    """Build a memory-safe optimizer for Robbie-300M (Adafactor or 8-bit AdamW)."""
    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    resolved = mode
    if resolved == "auto":
        resolved = "adamw8bit" if (HAS_BNB and bnb is not None) else "adafactor"

    # PyTorch Adafactor scales step sizes by max(eps2, RMS(param)). 2D weight matrices have RMS ~0.02
    # while 1D LayerNorm gains sit near 1.0, so scale 1D parameters down by 0.03 to match 2D updates.
    no_decay_scale = 0.03 if resolved == "adafactor" else 1.0
    groups = [
        {"params": decay_params, "weight_decay": weight_decay, "lr": lr, "lr_scale": 1.0},
        {"params": no_decay_params, "weight_decay": 0.0, "lr": lr * no_decay_scale, "lr_scale": no_decay_scale},
    ]

    if resolved == "adamw8bit":
        if not (HAS_BNB and bnb is not None):
            raise RuntimeError("bitsandbytes is not installed; use --optimizer adafactor or auto.")
        return bnb.optim.AdamW8bit(groups, lr=lr), "adamw8bit"
    if resolved == "adafactor":
        return torch.optim.Adafactor(groups, lr=lr, weight_decay=weight_decay), "adafactor"
    if resolved == "adamw":
        return torch.optim.AdamW(groups, lr=lr), "adamw"
    raise ValueError(f"Unsupported optimizer mode: {mode}")


def atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    val_examples: list[dict],
    pad_id: int,
    device: torch.device,
    batch_size: int,
    amp_enabled: bool,
) -> dict:
    """Evaluate total validation loss/perplexity plus patent vs replay subset breakdown."""
    model.eval()
    totals = {"all": [0.0, 0], "patent": [0.0, 0], "replay": [0.0, 0]}

    def _run_subset(key: str, subset: list[dict]):
        loss_sum = 0.0
        tok_count = 0
        for start in range(0, len(subset), batch_size):
            batch = subset[start : start + batch_size]
            x, y = collate_answers(batch, pad_id)
            x, y = x.to(device), y.to(device)
            valid_tokens = int((y != -100).sum().item())
            if valid_tokens == 0:
                continue
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                _, loss = model(x, y)
            loss_sum += float(loss.item()) * valid_tokens
            tok_count += valid_tokens
        totals[key] = [loss_sum, tok_count]

    patent_sub = [ex for ex in val_examples if str(ex.get("source", "")).startswith("patent")]
    replay_sub = [ex for ex in val_examples if not str(ex.get("source", "")).startswith("patent")]
    _run_subset("patent", patent_sub)
    _run_subset("replay", replay_sub)
    totals["all"] = [
        totals["patent"][0] + totals["replay"][0],
        totals["patent"][1] + totals["replay"][1],
    ]

    model.train()

    def _summarize(loss_sum: float, count: int):
        if count <= 0:
            return None, None
        mean_loss = loss_sum / count
        return mean_loss, math.exp(min(20.0, mean_loss))

    all_loss, all_ppl = _summarize(*totals["all"])
    pat_loss, pat_ppl = _summarize(*totals["patent"])
    rep_loss, rep_ppl = _summarize(*totals["replay"])
    return {
        "val_loss": all_loss if all_loss is not None else float("inf"),
        "val_perplexity": all_ppl if all_ppl is not None else float("inf"),
        "patent_val_loss": pat_loss,
        "patent_val_perplexity": pat_ppl,
        "replay_val_loss": rep_loss,
        "replay_val_perplexity": rep_ppl,
    }


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def run_dry_check(model: nn.Module, pad_id: int, device: torch.device, optimizer, scaler, batch_size: int, accum: int, guard: SafeVRAMGuard) -> dict:
    """Execute 2 synthetic forward/backward/step iterations and verify finite VRAM & weights."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    ctx = model.config.block_size
    amp_enabled = device.type == "cuda"
    model.train()
    before_norm = float(next(model.parameters()).detach().float().norm().item())
    t0 = time.perf_counter()
    for step in range(1, 3):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(accum):
            x = torch.randint(0, model.config.vocab_size, (batch_size, ctx), device=device)
            y = torch.randint(0, model.config.vocab_size, (batch_size, ctx), device=device)
            y[:, : ctx // 2] = -100
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                _, loss = model(x, y)
            if amp_enabled:
                scaler.scale(loss / accum).backward()
            else:
                (loss / accum).backward()
        if amp_enabled:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        guard.check(step)
    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_gb = torch.cuda.max_memory_allocated() / 1024 ** 3
        res_gb = torch.cuda.max_memory_reserved() / 1024 ** 3
    else:
        peak_gb = 0.0
        res_gb = 0.0
    after_norm = float(next(model.parameters()).detach().float().norm().item())
    if math.isnan(after_norm) or math.isinf(after_norm):
        raise RuntimeError("NaN/Inf detected during dry-run optimizer step!")
    elapsed = time.perf_counter() - t0
    return {
        "peak_alloc_gb": round(peak_gb, 3),
        "peak_reserved_gb": round(res_gb, 3),
        "two_step_sec": round(elapsed, 2),
        "weight_delta": round(abs(after_norm - before_norm), 6),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed/patent_300m_v2/answers")
    parser.add_argument("--resume", type=Path, default=ROOT / "checkpoints/stage2_300m_conversational_transformer.pt")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "checkpoints/patent_300m_v2")
    parser.add_argument("--canonical-out", type=Path, default=ROOT / "checkpoints/stage2_300m_conversational_transformer.pt")
    parser.add_argument("--canonical-source", choices=["latest", "best"], default="latest")
    parser.add_argument("--no-canonical-export", action="store_true")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation-steps", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.8e-3)
    parser.add_argument("--min-lr", type=float, default=1.8e-4)
    parser.add_argument("--optimizer", choices=["auto", "adafactor", "adamw8bit", "adamw"], default="auto")
    parser.add_argument("--vram-limit-gb", type=float, default=4.8)
    parser.add_argument("--cooldown-every", type=int, default=150)
    parser.add_argument("--cooldown-sec", type=float, default=8.0)
    parser.add_argument("--eval-every", type=int, default=105)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Run 2 CUDA steps to verify VRAM/numerics without saving")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.set_per_process_memory_fraction(min(0.85, (args.vram_limit_gb + 0.3) / 6.0))

    tokenizer_path = ROOT / "checkpoints/bpe_stage1_vocab.json"
    tokenizer = BPETokenizer.load(tokenizer_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"

    resume_path = args.resume if args.resume.is_absolute() else (ROOT / args.resume)
    if resume_path.is_file():
        payload = torch.load(resume_path, map_location="cpu", weights_only=False)
        config = payload["config"]
        model = RobbieTransformer(config)
        model.load_state_dict(payload["model_state_dict"])
        init_source = str(resume_path)
    else:
        config = TransformerConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=512,
            n_layer=24,
            n_head=16,
            n_embd=1024,
            dropout=0.05,
        )
        model = RobbieTransformer(config)
        init_source = "fresh_init"

    model.to(device)
    optimizer, opt_name = select_optimizer(model, args.optimizer, args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    guard = SafeVRAMGuard(limit_gb=args.vram_limit_gb, cooldown_every=args.cooldown_every, cooldown_sec=args.cooldown_sec)

    n_params = sum(p.numel() for p in model.parameters())
    print("=" * 70, flush=True)
    print(f"Robbie-300M Patent & Novelty Fine-Tuning ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')})", flush=True)
    print(f"  Init Weights: {init_source}", flush=True)
    print(f"  Params:       {n_params:,}", flush=True)
    print(f"  Device:       {device} | Optimizer: {opt_name} | LR: {args.lr:g} -> {args.min_lr:g}", flush=True)
    print(f"  VRAM Ceiling: {args.vram_limit_gb:.2f} GB | Batch: {args.batch_size} x {args.accumulation_steps} = {args.batch_size * args.accumulation_steps}", flush=True)
    print("=" * 70, flush=True)

    if args.dry_run:
        stats = run_dry_check(model, tokenizer.pad_token_id, device, optimizer, scaler, args.batch_size, args.accumulation_steps, guard)
        print(f"[DRY-RUN PASS] {json.dumps(stats)}", flush=True)
        return

    splits, _manifest = load_prepared(args.data_dir, tokenizer_path)
    train_data = list(splits["train"])
    val_data = list(splits["validation"])

    eff_batch = args.batch_size * args.accumulation_steps
    steps_per_epoch = math.ceil(len(train_data) / eff_batch)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(20, int(total_steps * 0.05))

    # Safe one-time backup of pre-patent canonical checkpoint before updating it
    backup_path = ROOT / "checkpoints/chat_300m_v1/pre_patent_stage2_300m.pt"
    if not args.no_canonical_export and args.canonical_out.is_file() and not backup_path.is_file():
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[Backup] Preserving original canonical 300M checkpoint -> {backup_path}", flush=True)
        shutil.copy2(args.canonical_out, backup_path)

    if amp_enabled:
        torch.cuda.empty_cache()

    baseline_val = evaluate_validation(model, val_data, tokenizer.pad_token_id, device, batch_size=args.batch_size, amp_enabled=amp_enabled)
    print(
        f"[Baseline Val] loss={baseline_val['val_loss']:.4f} PPL={baseline_val['val_perplexity']:.2f} | "
        f"patent={baseline_val['patent_val_loss']:.4f} | replay={baseline_val['replay_val_loss']:.4f}",
        flush=True,
    )

    best_val_loss = float("inf")
    global_step = 0
    history = [{"step": 0, "epoch": 0, **baseline_val}]
    start_time = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        epoch_rng = random.Random(args.seed + epoch * 97)
        epoch_indices = list(range(len(train_data)))
        epoch_rng.shuffle(epoch_indices)

        model.train()
        running_loss = 0.0
        running_steps = 0

        for step_in_ep in range(steps_per_epoch):
            group_start = step_in_ep * eff_batch
            group_idxs = epoch_indices[group_start : group_start + eff_batch]
            if not group_idxs:
                break

            cur_lr = _cosine_lr(global_step, total_steps, args.lr, warmup_steps, args.min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr * pg.get("lr_scale", 1.0)

            optimizer.zero_grad(set_to_none=True)
            micro_batches = [
                [train_data[i] for i in group_idxs[j : j + args.batch_size]]
                for j in range(0, len(group_idxs), args.batch_size)
            ]
            step_loss = 0.0
            n_micro = len(micro_batches)
            for mb in micro_batches:
                x, y = collate_answers(mb, tokenizer.pad_token_id)
                x, y = x.to(device), y.to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                    _, loss = model(x, y)
                step_loss += float(loss.item()) / n_micro
                if amp_enabled:
                    scaler.scale(loss / n_micro).backward()
                else:
                    (loss / n_micro).backward()

            if amp_enabled:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            global_step += 1
            running_loss += step_loss
            running_steps += 1
            guard.check(global_step)

            if global_step % 25 == 0 or global_step == 1:
                elapsed = time.perf_counter() - start_time
                sec_per_step = elapsed / global_step
                eta_min = (total_steps - global_step) * sec_per_step / 60.0
                vram_gb = (torch.cuda.memory_allocated() / 1024 ** 3) if amp_enabled else 0.0
                print(
                    f"[Ep {epoch}/{args.epochs} | Step {global_step}/{total_steps}] "
                    f"train_loss={running_loss / running_steps:.4f} lr={cur_lr:.2e} "
                    f"vram={vram_gb:.2f}GB rate={sec_per_step:.2f}s/step ETA={eta_min:.1f}m",
                    flush=True,
                )

            guard.cooldown_if_needed(global_step)

            should_eval = (global_step % args.eval_every == 0) or (step_in_ep == steps_per_epoch - 1)
            if should_eval:
                if amp_enabled:
                    torch.cuda.empty_cache()
                val_metrics = evaluate_validation(
                    model, val_data, tokenizer.pad_token_id, device, batch_size=args.batch_size, amp_enabled=amp_enabled
                )
                entry = {"step": global_step, "epoch": epoch, "train_loss": running_loss / running_steps, **val_metrics}
                history.append(entry)
                print(
                    f"  --> [Val @ Step {global_step}] total_loss={val_metrics['val_loss']:.4f} "
                    f"PPL={val_metrics['val_perplexity']:.2f} | "
                    f"patent_loss={val_metrics['patent_val_loss']:.4f} (PPL {val_metrics['patent_val_perplexity']:.2f}) | "
                    f"replay_loss={val_metrics['replay_val_loss']:.4f}",
                    flush=True,
                )
                ckpt_payload = {
                    "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "config": config,
                    "epoch": epoch,
                    "step": global_step,
                    "val_loss": val_metrics["val_loss"],
                    "val_perplexity": val_metrics["val_perplexity"],
                    "patent_val_loss": val_metrics["patent_val_loss"],
                    "replay_val_loss": val_metrics["replay_val_loss"],
                    "dialogue_format": "assistant-eos-v1",
                    "specialization": "patent_novelty_all_domains",
                    "dataset_examples": len(train_data),
                }
                atomic_save(ckpt_payload, args.output_dir / "latest_model.pt")
                if val_metrics["val_loss"] < best_val_loss:
                    best_val_loss = val_metrics["val_loss"]
                    atomic_save(ckpt_payload, args.output_dir / "best_model.pt")
                    print(f"  --> [Best Saved] val_loss improved to {best_val_loss:.4f}", flush=True)
                (args.output_dir / "training_history.json").parent.mkdir(parents=True, exist_ok=True)
                (args.output_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
                running_loss = 0.0
                running_steps = 0

    src_name = "latest_model.pt" if args.canonical_source == "latest" else "best_model.pt"
    export_file = args.output_dir / src_name
    if not args.no_canonical_export and export_file.is_file():
        tmp_canon = args.canonical_out.with_suffix(".pt.tmp")
        shutil.copy2(export_file, tmp_canon)
        os.replace(tmp_canon, args.canonical_out)
        print(f"\n[Canonical Export] Updated {args.canonical_out} from {export_file.name} (best_val_loss={best_val_loss:.4f}).", flush=True)

    total_min = (time.perf_counter() - start_time) / 60.0
    print(f"\nCompleted Robbie-300M Patent Training in {total_min:.1f} minutes! Best val_loss={best_val_loss:.4f}", flush=True)


if __name__ == "__main__":
    main()
