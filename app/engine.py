"""Model plumbing.

`SlayerSampler` is the real thing: official model code from the HF repo
(vendor/slayer) - `load_slayer` for weights, `chatfmt` for the exact
training-time prompt, `model_io._kv_step`/`_pick` for the KV-cached decode. We
only add a token-by-token yield so the UI can stream.

`ScriptedSampler` replays a hand-written transcript through the same tokenizer
and the same game loop, so the game logic can be tested without a GPU and the
app can run in a labelled demo mode. It never pretends to be the model.
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Protocol

SYSTEM_PROMPT = (
    "Jesteś Slayer — prywatny, dwujęzyczny asystent. Używaj narzędzi tylko wtedy, "
    "gdy są potrzebne, i nigdy nie wymyślaj ich wyników."
)


class Sampler(Protocol):
    def stream(self, prompt_ids: list[int], max_new_tokens: int, stop_ids: set[int]) -> Iterator[int]: ...


@dataclass(frozen=True)
class Chat:
    """What the game needs from the chat protocol: render prompts, parse calls."""

    fmt: object
    parse: Callable[[str], tuple[list[dict], list[str]]]


def _load_vendor(model_dir: Path):
    """Import chatfmt/load_slayer/model_io as top-level modules from the model dir."""
    d = str(model_dir.resolve())
    if d not in sys.path:
        sys.path.insert(0, d)
    import chatfmt
    import load_slayer
    import model_io

    return chatfmt, load_slayer, model_io


class SlayerSampler:
    def __init__(self, model_dir: str | Path, device: str = "auto"):
        import torch

        self.dir = Path(model_dir)
        _, load_slayer, self.model_io = _load_vendor(self.dir)
        self.torch = torch

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32

        model = load_slayer.load(str(self.dir))
        self.model = model.to(device=self.device, dtype=self.dtype).eval()
        self.cfg = self.model.cfg
        self.block = int(getattr(self.cfg, "block", 4096))
        if not self.model_io.kv_supported(self.model):
            raise RuntimeError(
                "this checkpoint config does not match the published KV path "
                "(qk_norm + value_residual + interleaved RoPE, MHA)"
            )

    def stream(self, prompt_ids: list[int], max_new_tokens: int, stop_ids: set[int]) -> Iterator[int]:
        torch = self.torch
        m = self.model
        model_io = self.model_io
        ids = list(prompt_ids)[-self.block:]
        n = min(self.block, len(ids) + max_new_tokens)
        head_dim = m.blocks[0].d // m.blocks[0].nh
        cache = {
            "n": 0,
            "K": [torch.empty((1, b.nkv, n, head_dim), dtype=self.dtype, device=self.device) for b in m.blocks],
            "V": [torch.empty((1, b.nkv, n, head_dim), dtype=self.dtype, device=self.device) for b in m.blocks],
        }
        theta = float(m.cfg.rope_theta)
        out: list[int] = []
        with torch.inference_mode():
            logits = model_io._kv_step(m, torch.tensor([ids], device=self.device), cache, theta)
            while len(out) < max_new_tokens:
                # greedy + a light repetition penalty: the card reports plain
                # greedy loops in ~8% of answers, which would stall the game.
                token = model_io._pick(logits.float(), out, 0.0, 1.0, 1.1, None)
                if token in stop_ids:
                    return
                out.append(token)
                yield token
                if cache["n"] >= n:
                    return
                logits = model_io._kv_step(m, torch.tensor([[token]], device=self.device), cache, theta)


class ScriptedSampler:
    """Replays scripted assistant turns, tokenized with the real tokenizer."""

    def __init__(self, turns: list[str], tokenizer, delay: float = 0.01):
        self.turns = list(turns)
        self.tok = tokenizer
        self.delay = delay
        self._next = 0

    def stream(self, prompt_ids: list[int], max_new_tokens: int, stop_ids: set[int]) -> Iterator[int]:
        if self._next >= len(self.turns):
            return
        text = self.turns[self._next]
        self._next += 1
        ids = self.tok.encode(text, add_special_tokens=False).ids[:max_new_tokens]
        for token in ids:
            if token in stop_ids:
                return
            if self.delay:
                time.sleep(self.delay)
            yield token


@dataclass
class Engine:
    chat: Chat
    factory: Callable[[object], Sampler]
    label: str
    mode: str
    tokenizer: object = None
    device: str = ""
    dtype: str = ""
    params: int = 0


def build_engine(mode: str, model_dir: str | Path, device: str = "auto") -> Engine:
    from tokenizers import Tokenizer

    from .demo import SCRIPTS

    model_dir = Path(model_dir)
    tok_file = model_dir / "tokenizer.json"
    if not tok_file.exists():
        raise RuntimeError(f"{tok_file} is missing - run `python vendor/fetch.py --code`")
    tokenizer = Tokenizer.from_file(str(tok_file))
    chatfmt, _, _ = _load_vendor(model_dir)

    if mode == "script":
        return Engine(
            chat=Chat(fmt=chatfmt.Fmt(tokenizer), parse=chatfmt.parse_calls),
            factory=lambda task: ScriptedSampler(SCRIPTS.get(task.id, []), tokenizer),
            label="demo · skrypt, nie model",
            mode="script",
            tokenizer=tokenizer,
        )

    sampler = SlayerSampler(model_dir, device=device)
    return Engine(
        chat=Chat(fmt=chatfmt.Fmt(tokenizer), parse=chatfmt.parse_calls),
        factory=lambda task: sampler,
        label=f"Slayer1B 1.10 Instruct · {sampler.device.type} · {str(sampler.dtype).split('.')[-1]}",
        mode="slayer",
        tokenizer=tokenizer,
        device=str(sampler.device),
        dtype=str(sampler.dtype).split(".")[-1],
        params=sum(p.numel() for p in sampler.model.parameters()),
    )


def env_mode() -> str:
    return os.environ.get("SLAYER_MODE", "slayer").strip().lower()
