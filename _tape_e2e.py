"""End-to-end: the repo's `pct` task, tape path vs the measured tool path.

Tool path (already measured, results/tasks-6.json): 682 s, 48 generated tokens, PASS.
Tape path (here): the host has gated "compute", so the prompt is rendered WITHOUT tools,
the writer marks the operands, the exact reducer computes 441, the digit reader injects
4-9-1 one position at a time, and the model emits three tokens.

    python _tape_e2e.py
"""
from __future__ import annotations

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

from app.engine import SYSTEM_PROMPT  # noqa: E402
from app.tasks import TASKS_BY_ID  # noqa: E402

DIGITS = set("0123456789")


def make_item(rng: random.Random) -> dict:
    a = rng.randint(2, 95)
    b = rng.randint(2, 90) * 100
    return {"goal": f"Ile to {a}% z {b}? Podaj samą liczbę.", "tape": [str(a), str(b)],
            "answer": str(int((Decimal(a) * Decimal(b) / 100).to_integral_value()))}


def digit_flags(tok, ids):
    out = []
    for t in ids:
        s = (tok.id_to_token(t) or "").replace("\u0120", "").strip()
        out.append(bool(s) and set(s) <= DIGITS)
    return out


def tape_from_flags(tok, ids, flags):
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


class SymbolReader(torch.nn.Module):
    def __init__(self, d, emb=64, max_pos=6):
        super().__init__()
        self.emb = torch.nn.Embedding(10, emb)
        self.pos = torch.nn.Embedding(max_pos, emb)
        self.out = torch.nn.Linear(emb, d)
        torch.nn.init.zeros_(self.out.weight)
        torch.nn.init.zeros_(self.out.bias)

    def forward(self, digits, n_pos):
        x = self.emb(digits.clamp(min=0)) + self.pos(torch.arange(n_pos))[None, :, :]
        return self.out(x)

    def step(self, digit, t):
        return self.out(self.emb(torch.tensor([digit])) + self.pos(torch.tensor([t])))[0]


def main() -> int:
    model_dir = str(ROOT / "models" / "slayer")
    sys.path.insert(0, model_dir)
    import chatfmt
    import load_slayer
    import model_io
    from tokenizers import Tokenizer

    torch.set_num_threads(8)
    tok = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
    fmt = chatfmt.Fmt(tok)

    digit_tok = {int(d): fmt.enc(d)[0] for d in "0123456789"}
    digit_ids = [digit_tok[d] for d in range(10)]

    cache = ROOT / ".tmp" / "tape-digits-H-140.pt"
    if not cache.exists():
        raise SystemExit("missing cached family states; run _tape_digits2.py first")
    H = torch.load(cache, weights_only=False)
    W = torch.load(ROOT / ".tmp" / "tape-W.pt", weights_only=True)
    Wd = W[digit_ids]

    rng = random.Random(23)
    fam = [make_item(rng) for _ in range(140)]
    for it in fam:
        it["prompt"] = fmt.prompt_ids([{"role": "system", "content": SYSTEM_PROMPT},
                                       {"role": "user", "content": it["goal"]}], None)
        it["digits"] = [int(c) for c in it["answer"]]

    # ---- writer (on the cached family)
    Xtr = torch.cat([H[i][:len(fam[i]["prompt"])] for i in range(100)])
    ytr = torch.cat([torch.tensor([1.0 if f else 0.0 for f in
                                   digit_flags(tok, fam[i]["prompt"])]) for i in range(100)])
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    head = torch.nn.Linear(W.shape[1], 1)
    pw = torch.tensor([(len(ytr) - ytr.sum()) / ytr.sum().clamp(min=1)])
    opt = torch.optim.AdamW(head.parameters(), lr=0.05, weight_decay=1e-3)
    for _ in range(300):
        opt.zero_grad()
        torch.nn.functional.binary_cross_entropy_with_logits(
            head((Xtr - mu) / sd).squeeze(-1), ytr, pos_weight=pw).backward()
        opt.step()

    # ---- digit reader (on the cached family)
    L = max(len(fam[i]["digits"]) for i in range(100))
    hv = torch.zeros(100, L, W.shape[1])
    dg = torch.zeros(100, L, dtype=torch.long)
    tg = torch.full((100, L), -100, dtype=torch.long)
    for r in range(100):
        a = H[r][len(fam[r]["prompt"]):]
        hv[r, : a.shape[0]] = a
        dg[r, : len(fam[r]["digits"])] = torch.tensor(fam[r]["digits"])
        tg[r, : len(fam[r]["digits"])] = torch.tensor(fam[r]["digits"])
    reader = SymbolReader(W.shape[1])
    opt_r = torch.optim.AdamW(reader.parameters(), lr=3e-3, weight_decay=1e-6)
    for _ in range(400):
        opt_r.zero_grad()
        logits = (hv + reader(dg, L)) @ Wd.T
        torch.nn.functional.cross_entropy(logits.reshape(-1, 10), tg.reshape(-1),
                                          ignore_index=-100).backward()
        opt_r.step()

    # ---- the actual task, tape path
    task = TASKS_BY_ID["pct"]
    print(f"task: {task.goal!r} (expected {task.check.__name__})", flush=True)

    model = load_slayer.load(model_dir)
    cap: dict = {}
    model.lnf.register_forward_hook(lambda m, i, o: cap.__setitem__("h", o.detach()))

    t0 = time.time()
    ids = fmt.prompt_ids([{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": task.goal}], None)          # no tools
    with torch.inference_mode():
        model(torch.tensor([ids]))
    h = cap["h"][0]
    t_fwd = time.time() - t0

    with torch.inference_mode():
        p = head((h - mu) / sd).squeeze(-1).sigmoid()
    flags = [bool(v > 0.5) for v in p.tolist()]
    tape = tape_from_flags(tok, ids, flags)
    t_tape = time.time() - t0
    print(f"  writer tape={tape}  ({t_tape:.1f}s incl. forward {t_fwd:.1f}s)", flush=True)

    red = None
    if len(tape) == 2:
        red = str(int((Decimal(tape[0]) * Decimal(tape[1]) / 100).to_integral_value()))
    print(f"  reduced={red!r} (task expects 441)", flush=True)
    dig = [int(c) for c in (red or "")]

    # ---- generate exactly len(digits) tokens with per-position injection
    theta = float(model.cfg.rope_theta)
    hd = model.blocks[0].d // model.blocks[0].nh
    dt = next(model.parameters()).dtype
    n = len(ids) + len(dig)
    cache_kv = {"n": 0,
                "K": [torch.empty((1, b.nkv, n, hd), dtype=dt) for b in model.blocks],
                "V": [torch.empty((1, b.nkv, n, hd), dtype=dt) for b in model.blocks]}
    out: list[int] = []
    t0 = time.time()
    with torch.inference_mode():
        logits = model_io._kv_step(model, torch.tensor([ids]), cache_kv, theta)
        for t, d in enumerate(dig):
            logits = logits + (W @ reader.step(d, t))
            nxt = int(logits.argmax())
            out.append(nxt)
            if t + 1 < len(dig):
                logits = model_io._kv_step(model, torch.tensor([[nxt]]), cache_kv, theta)
    t_gen = time.time() - t0
    text = tok.decode(out, skip_special_tokens=True)
    digits = "".join(re.findall(r"\d", text))
    print(f"  generated={text!r} -> digits {digits} · decode {t_gen:.1f}s", flush=True)

    passed, reason = task.check([], __import__("app.world", fromlist=["World"]).World(), digits)
    print(f"  checker: {'PASS' if passed else 'fail'} ({reason})", flush=True)

    res = {"task": "pct", "goal": task.goal, "tape": tape, "reduced": red,
           "generated": text, "digits": digits, "passed": passed,
           "forward_s": round(t_fwd, 1), "decode_s": round(t_gen, 1),
           "total_s": round(t_tape + t_gen, 1),
           "tool_path_s": 682.0, "tool_path_tokens": 48}
    out_p = ROOT / "results" / "tape-e2e-pct.json"
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False), flush=True)
    print("wrote", out_p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
