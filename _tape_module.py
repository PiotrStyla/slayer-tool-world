"""End-to-end Frozen Tape Module on Slayer1B: writer -> exact reducer -> learned reader.

Faithful to arXiv 2611.00783 in the parts that matter here:
  * writer  : per-token linear head on Slayer's post-lnf hidden states, trained on
              labelled tapes (digit spans) -> tape = the operands, in prompt order,
  * reducer : the paper's "swap" configuration - exact Decimal arithmetic on the tape
              (the authors note learned execution does not beat code),
  * reader  : small MLP (Fourier features of the result -> d=2048) whose output is
              ADDED to the hidden state at the last prompt position, trained on
              answer-token loss with the 1B host fully frozen.

Injection sits right before the tied head, so logits(h + v) = head(h) + W v: one
frozen forward per prompt, and the reader trains in seconds.

The family is chosen so the reduced value is a single token (the paper's setting:
"reduce the tape to one symbol"): "Jaka jest reszta z dzielenia A przez B?" -> A % B.

    python _tape_module.py --n-train 160 --n-eval 40 --gen-eval 10
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from decimal import Decimal
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

DIGITS = set("0123456789")


def make_item(rng: random.Random) -> dict:
    a = rng.randint(1000, 9999)
    b = rng.randint(3, 13)
    return {"goal": f"Jaka jest reszta z dzielenia {a} przez {b}? Podaj samą liczbę.",
            "tape": [str(a), str(b)], "answer": str(a % b)}


def digit_flags(tok, ids: list[int]) -> list[bool]:
    out = []
    for t in ids:
        s = (tok.id_to_token(t) or "").replace("\u0120", "").strip()
        out.append(bool(s) and set(s) <= DIGITS)
    return out


def tape_from_flags(tok, ids: list[int], flags: list[bool]) -> list[str]:
    tape, cur = [], ""
    for i, f in enumerate(flags):
        if f:
            cur += (tok.id_to_token(ids[i]) or "").replace("\u0120", "")
        elif cur:
            tape.append(cur)
            cur = ""
    if cur:
        tape.append(cur)
    return tape


def reduce_tape(tape: list[str]) -> str | None:
    """Exact reduction: [A, B] -> A mod B."""
    try:
        if len(tape) != 2:
            return None
        return str(int(Decimal(tape[0])) % int(Decimal(tape[1])))
    except Exception:
        return None


class Reader(torch.nn.Module):
    """Maps a reduced symbol (a small integer) to a d-dim vector."""

    def __init__(self, d: int, k: int = 6, hidden: int = 256):
        super().__init__()
        self.k = k
        self.net = torch.nn.Sequential(
            torch.nn.Linear(1 + 2 * k, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, d))
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)

    def feats(self, r: torch.Tensor) -> torch.Tensor:
        x = r / 100.0
        cols = [x]
        for j in range(1, self.k + 1):
            cols.append(torch.sin(2 * math.pi * j * x))
            cols.append(torch.cos(2 * math.pi * j * x))
        return torch.stack(cols, dim=-1)

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        return self.net(self.feats(r))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=160)
    ap.add_argument("--n-eval", type=int, default=40)
    ap.add_argument("--gen-eval", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--model", default=str(ROOT / "models" / "slayer"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    sys.path.insert(0, args.model)
    import chatfmt
    import load_slayer
    import model_io
    from tokenizers import Tokenizer

    torch.set_num_threads(8)
    tok = Tokenizer.from_file(str(Path(args.model) / "tokenizer.json"))
    fmt = chatfmt.Fmt(tok)
    system = ("Jesteś Slayer — prywatny, dwujęzyczny asystent. Używaj narzędzi tylko wtedy, "
              "gdy są potrzebne, i nigdy nie wymyślaj ich wyników.")

    t0 = time.time()
    model = load_slayer.load(args.model)
    W = model.head.weight.detach()            # (vocab, d), tied to tok.weight
    cap: dict = {}
    model.lnf.register_forward_hook(lambda m, i, o: cap.__setitem__("h", o.detach()))
    print(f"model loaded in {time.time()-t0:.1f}s · d={W.shape[1]} · vocab={W.shape[0]}", flush=True)

    rng = random.Random(11)
    items = [make_item(rng) for _ in range(args.n_train + args.n_eval)]
    for it in items:
        it["ids"] = fmt.prompt_ids([{"role": "system", "content": system},
                                    {"role": "user", "content": it["goal"]}], None)
        it["ans_ids"] = fmt.enc(it["answer"])
        assert len(it["ans_ids"]) == 1, ("answer is not a single token", it["answer"], it["ans_ids"])
        it["gold_tape"] = tape_from_flags(tok, it["ids"], digit_flags(tok, it["ids"]))
        assert it["gold_tape"] == it["tape"], (it["goal"], it["gold_tape"], it["tape"])

    # ---- one batched frozen pass: per-position states for every prompt
    F: list = [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    t0 = time.time()
    for s in range(0, len(order), args.batch):
        idxs = order[s:s + args.batch]
        width = max(len(items[i]["ids"]) for i in idxs)
        pad = [items[i]["ids"] + [0] * (width - len(items[i]["ids"])) for i in idxs]
        with torch.inference_mode():
            model(torch.tensor(pad))
        h = cap["h"]
        for b, i in enumerate(idxs):
            F[i] = h[b, :len(items[i]["ids"])].clone()
    H = torch.stack([F[i][-1] for i in range(len(items))])
    print(f"frozen forward for {len(items)} prompts: {time.time()-t0:.0f}s", flush=True)

    train_idx = list(range(args.n_train))
    eval_idx = list(range(args.n_train, len(items)))

    # ---- writer: linear head per token (labels = tape spans)
    Xtr = torch.cat([F[i] for i in train_idx])
    ytr = torch.cat([torch.tensor([1.0 if f else 0.0 for f in digit_flags(tok, items[i]["ids"])])
                     for i in train_idx])
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    head = torch.nn.Linear(W.shape[1], 1)
    pos_weight = torch.tensor([(len(ytr) - ytr.sum()) / ytr.sum().clamp(min=1)])
    opt = torch.optim.AdamW(head.parameters(), lr=0.05, weight_decay=1e-3)
    for _ in range(300):
        opt.zero_grad()
        torch.nn.functional.binary_cross_entropy_with_logits(
            head((Xtr - mu) / sd).squeeze(-1), ytr, pos_weight=pos_weight).backward()
        opt.step()
    print(f"writer trained on {len(ytr)} tokens", flush=True)

    def tape_for(i: int) -> list[str]:
        with torch.inference_mode():
            p = head((F[i] - mu) / sd).squeeze(-1).sigmoid()
        return tape_from_flags(tok, items[i]["ids"], [bool(v > 0.5) for v in p.tolist()])

    # ---- writer + exact reducer on train items -> (result, answer token) pairs
    kept = []
    for i in train_idx:
        red = reduce_tape(tape_for(i))
        if red is not None and red == items[i]["answer"]:
            kept.append((i, Decimal(red)))
    print(f"tape+reducer correct on {len(kept)}/{len(train_idx)} train items", flush=True)

    # ---- reader: trained by answer-token loss, host frozen
    reader = Reader(W.shape[1])
    opt_r = torch.optim.AdamW(reader.parameters(), lr=3e-3, weight_decay=1e-4)
    tgt = torch.tensor([items[i]["ans_ids"][0] for i, _ in kept])
    h_last = torch.stack([H[i] for i, _ in kept])
    rvals = torch.tensor([float(v) for _, v in kept])
    loss = None
    for _ in range(args.steps):
        opt_r.zero_grad()
        v = reader(rvals)
        loss = torch.nn.functional.cross_entropy((h_last + v) @ W.T, tgt)
        loss.backward()
        opt_r.step()
    print(f"reader trained ({args.steps} steps), last CE {loss.item():.4f}", flush=True)

    # ---- eval 1: first-token argmax, base vs reader
    reds = {i: reduce_tape(tape_for(i)) for i in eval_idx}
    valid = [i for i in eval_idx if reds[i] is not None]
    tgt_e = torch.tensor([items[i]["ans_ids"][0] for i in valid])
    h_e = torch.stack([H[i] for i in valid])
    rv = torch.tensor([float(Decimal(reds[i])) for i in valid])
    with torch.inference_mode():
        base = (h_e @ W.T).argmax(-1)
        inj = (h_e + reader(rv)) @ W.T
        arg = inj.argmax(-1)
    acc0 = float((base == tgt_e).float().mean())
    acc1 = float((arg == tgt_e).float().mean())
    print(f"first-token argmax: base {acc0:.1%} · reader {acc1:.1%} (n={len(valid)})", flush=True)

    # ---- eval 2: the single symbol the model emits, reader on / off
    def first_token_of(i: int, v: torch.Tensor | None) -> int:
        theta = float(model.cfg.rope_theta)
        ids = list(items[i]["ids"])
        hd = model.blocks[0].d // model.blocks[0].nh
        dt = next(model.parameters()).dtype
        n = len(ids) + 1
        cache = {"n": 0,
                 "K": [torch.empty((1, b.nkv, n, hd), dtype=dt) for b in model.blocks],
                 "V": [torch.empty((1, b.nkv, n, hd), dtype=dt) for b in model.blocks]}
        with torch.inference_mode():
            logits = model_io._kv_step(model, torch.tensor([ids]), cache, theta)
            if v is not None:
                logits = logits + (W @ v)
        return int(logits.argmax())

    gen_rows = []
    for i in valid[: args.gen_eval]:
        v_i = reader(torch.tensor([float(Decimal(reds[i]))]))[0]
        tb = first_token_of(i, None)
        ti = first_token_of(i, v_i)
        gen_rows.append({"goal": items[i]["goal"], "answer": items[i]["answer"],
                         "tape": tape_for(i), "base_tok": tok.id_to_token(tb),
                         "reader_tok": tok.id_to_token(ti), "base_ok": tb == items[i]["ans_ids"][0],
                         "reader_ok": ti == items[i]["ans_ids"][0]})
        print(f"  {items[i]['goal'][:52]!r}\n     base={tok.id_to_token(tb)!r} "
              f"reader={tok.id_to_token(ti)!r} (expected {items[i]['answer']!r})", flush=True)

    res = {"n_train": args.n_train, "n_eval": len(valid), "gen_eval": len(gen_rows),
           "tape_ok_train": len(kept), "first_token_base": acc0, "first_token_reader": acc1,
           "gen_base_ok": sum(r["base_ok"] for r in gen_rows),
           "gen_reader_ok": sum(r["reader_ok"] for r in gen_rows), "gen": gen_rows}
    out = Path(args.out) if args.out else ROOT / ".tmp" / "tape-module.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "gen"}, ensure_ascii=False), flush=True)
    print("wrote", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
