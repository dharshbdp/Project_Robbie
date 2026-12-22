"""Small, reproducible last-block adaptation of the installed Studio checkpoint."""

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from chat_model import ROOT, load_chat
from train_300m_chat import SafeVRAMGuard
from robbie.core.data.chat_data import collate_answers, encode_conversation, load_prepared


def run(output, continue_from=None, export_blend=None):
    if export_blend and (not continue_from or export_blend.exists() or export_blend == output):
        raise ValueError("Exporting a blend requires a continuation and a separate unused output path.")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    rng = random.Random(41)
    torch.manual_seed(41)
    guard = SafeVRAMGuard(limit_gb=2.7)
    chat = load_chat(continue_from or ROOT / "checkpoints/stage2_300m_conversational_transformer.pt",
                     device="cuda")
    model = chat.model
    model.requires_grad_(False)
    trainable_blocks = 4 if continue_from else 2
    model.blocks[-trainable_blocks:].requires_grad_(True)
    model.ln_f.requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0.00003 if continue_from else 0.00006)
    scaler = torch.amp.GradScaler("cuda")
    splits, _ = load_prepared(ROOT / "data/processed/clean_chat_topical_v1/answers",
                              ROOT / "checkpoints/bpe_stage1_vocab.json")
    train = [s for s in splits["train"] if len(s["tokens"]) <= 256]
    if continue_from:
        train = list(splits["train"])
        dialogs = json.loads((ROOT / "data/curated/everyday_followups.json").read_text())
        for turns in dialogs:
            messages = [{"role": "assistant" if i % 2 else "user", "content": turn}
                        for i, turn in enumerate(turns)]
            train.extend(encode_conversation(messages, chat.tokenizer, 512, assistant_eos=True) * 10)
    rng.shuffle(train)

    def batch_loss(batch):
        x, y = collate_answers(batch, chat.tokenizer.pad_token_id)
        with torch.autocast("cuda", dtype=torch.float16):
            logits, _ = model(x.cuda())
            loss = F.cross_entropy(logits.flatten(0, 1), y.cuda().flatten())
        return loss, (y != -100).sum().item()

    @torch.no_grad()
    def evaluate(rows):
        model.eval()
        total = count = 0
        for start in range(0, len(rows), 2):
            loss, tokens = batch_loss(rows[start:start + 2])
            total += loss.item() * tokens
            count += tokens
        return total / count

    print("Test before:", evaluate(splits["test"]), flush=True)
    best = evaluate(splits["validation"])
    print("Validation before:", best, flush=True)
    steps = len(train) // 4 if continue_from else min(400, len(train) // 4)
    for step in range(1, steps + 1):
        guard.check(step)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss, _ = batch_loss(train[4 * step - 4:4 * step])
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(optimizer)
        scaler.update()
        if step % (300 if continue_from else 100) == 0 or step == steps:
            score = evaluate(splits["validation"])
            print("Step", step, "validation", score, flush=True)
            if score < best:
                best = score
                temporary = output.with_suffix(".tmp")
                torch.save({"model_state_dict": model.state_dict(), "config": model.config,
                            "dialogue_format": "assistant-eos-v1", "step": step,
                            "val_loss": score}, temporary)
                temporary.replace(output)
    if output.exists():
        model.load_state_dict(torch.load(output, map_location="cpu", weights_only=False)["model_state_dict"])
        print("Selected checkpoint test:", evaluate(splits["test"]), flush=True)
        if export_blend:
            start = torch.load(continue_from, map_location="cpu", weights_only=False)
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if parameter.requires_grad:
                        parameter.lerp_(start["model_state_dict"][name].to(parameter.device), 0.5)
            print("Blend test:", evaluate(splits["test"]), flush=True)
            export_blend.parent.mkdir(parents=True, exist_ok=True)
            temporary = export_blend.with_suffix(".tmp")
            torch.save({"model_state_dict": model.state_dict(), "config": model.config,
                        "dialogue_format": "assistant-eos-v1",
                        "generation": {"temperature": 0.0, "repetition_penalty": 1.05}}, temporary)
            temporary.replace(export_blend)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--continue-from", type=Path)
    parser.add_argument("--export-blend", type=Path)
    args = parser.parse_args()
    run(args.output, args.continue_from, args.export_blend)
