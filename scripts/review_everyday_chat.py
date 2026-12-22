"""Replay everyday conversations through the Studio router in isolated sessions."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from chat_model import load_chat
from robbie.core.conversation.engine import ChatEngine


CONVERSATIONS = (
    ("Hello Robbie", "Where are you", "Who is the current prime minister of Israel",
     "Do you know how many parameters you have ?", "What ?"),
    ("Hey Robbie!", "Can we just talk for a minute?", "Something funny happened today."),
    ("I'm learning to play the drums.", "Just a few weeks.", "What do you mean?"),
    ("I had a really long day.", "I missed my train.", "I don't need advice."),
    ("I finally passed my driving test!", "I was nervous about parking."),
    ("Can I tell you something?", "My brother is coming home tomorrow."),
    ("Hello", "What can you do", "Hello", "what makes a good friend"),
    ("My sketchbook is full as of today!", "Mostly pencil drawings of old trees."),
    ("I have twenty minutes before my bus. Suggest something quiet.", "My book is at home."),
    ("I keep losing my place when I read.",),
    ("Guess what arrived in the mail!", "A postcard from my cousin."),
    ("I picked up a new hobby yesterday.", "Photography, mostly landscapes."),
    ("I'm excited about tomorrow.", "It's my first day in the school choir."),
    ("What is RAM used for?",),
    ("What is a provisional patent?",),
)


def review(path, device):
    chat = load_chat(path, device=device)
    for turns in CONVERSATIONS:
        torch.manual_seed(41)
        engine = ChatEngine(chat.model, chat.tokenizer, device=device, max_tokens=200,
                            temperature=0, repetition_penalty=1.05)
        with patch("robbie.research.ResearchAssistant") as research:
            research.return_value.answer_query.return_value = "[web lookup]"
            for turn in turns:
                print(f"{turn}\n  {engine.respond(turn)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()
    review(args.checkpoint, args.device)
