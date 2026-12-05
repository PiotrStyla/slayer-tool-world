"""Multi-token answers, fifth design: feed the reader the DIGITS, not the value.

The value-fed readers failed because "value -> hidden vector" must encode a
sawtooth, discontinuous digit function (CE 0.008 on train, 2/40 held-out). The
reducer already produces the digit string, so the reader can take the symbols:

    v_t = out( emb(d_t) + pos(t) ),  d_t = t-th digit of the reduced result

That is a 10-symbol alphabet per position - exactly what the paper's reader maps -
so it should generalise by construction. This measures whether multi-token injection
is then an engineering detail rather than a research problem.

    python _tape_digits2.py --n-train 100 --n-eval 40 --steps 800
"""
from __future__ import annotations

import argparse
import json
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
    a = rng.randint(2, 95)
    b = rng.randint(2, 90) * 100
    ans = int((Decimal(a) * Decimal(b) / 100).to_integral_value())
    return {"goal": f"Ile to {a}% z {b}? Podaj samą liczbę.", "tape": [str(a), str(b)],
            "answer": str(ans)}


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
    try:
        if len(tape) != 2:
            return None
        return str(int((Decimal(tape[0]) * Decimal(tape[1]) / 100).to_integral_value()))
    except Exception:
        return None


class SymbolReader(torch.nn.Module):
    def __init__(self, d: int, emb: int = 64, max_pos: int = 6):
        super().__init__()
        self.emb = torch.nn.Embedding(10, emb)
        self.pos = torch.nn.Embedding(max_pos, emb)
        self.out = torch.nn.Linear(emb, d)
        torch.nn.init.zeros_(self.out.weight)
        torch.nn.init.zeros_(self.out.bias)

    def forward(self, digits: torch.Tensor, n_pos: int) -> torch.Tensor:      # [N,L] -> [N,L,d]
        x = self.emb(digits.clamp(min=0)) + self.pos(torch.arange(n_pos))[None, :, :]
        return self.out(x)

    def step(self, digit: int, t: int) -> torch.Tensor:                       # [d]
        return self.out(self.emb(torch.tensor([digit])) + self.pos(torch.tensor([t])))[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=100)
    ap.add_argument("--n-eval", type=int, default=40)
    ap.add_argument("--gen-eval", type=int, default=4)
    ap.add_argument("--steps", type=int, default=800)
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

    digit_tok = {}
    for d in "0123456789":
        ids = fmt.enc(d)
        assert len(ids) == 1, (d, ids)
        digit_tok[int(d)] = ids[0]
    digit_ids = [digit_tok[d] for d in range(10)]

    rng = random.Random(23)
    items = [make_item(rng) for _ in range(args.n_train + args.n_eval)]
    for it in items:
        it["prompt"] = fmt.prompt_ids([{"role": "system", "content": system},
                                       {"role": "user", "content": it["goal"]}], None)
        it["digits"] = [int(c) for c in it["answer"]]
        it["full"] = it["prompt"] + [digit_tok[d] for d in it["digits"]]
        it["gold_tape"] = tape_from_flags(tok, it["prompt"], digit_flags(tok, it["prompt"]))
        assert it["gold_tape"] == it["tape"]

    cache = ROOT / ".tmp" / f"tape-digits-H-{len(items)}.pt"
    if cache.exists():
        H = torch.load(cache, weights_only=False)
        W = torch.load(ROOT / ".tmp" / "tape-W.pt", weights_only=True)
        model = load_slayer.load(args.model) if args.gen_eval else None
        print(f"cached hidden states: {cache.name}", flush=True)
    else:
        model = load_slayer.load(args.model)
        W = model.head.weight.detach()
        torch.save(W, ROOT / ".tmp" / "tape-W.pt")
        cap: dict = {}
        model.lnf.register_forward_hook(lambda m, i, o: cap.__setitem__("h", o.detach()))
        H = [None] * len(items)
        order = sorted(range(len(items)), key=lambda i: len(items[i]["full"]))
        t0 = time.time()
        for s in range(0, len(order), 16):
            idxs = order[s:s + 16]
            width = max(len(items[i]["full"]) for i in idxs)
            pad = [items[i]["full"] + [0] * (width - len(items[i]["full"])) for i in idxs]
            with torch.inference_mode():
                model(torch.tensor(pad))
            h = cap["h"]
            for b, i in enumerate(idxs):
                H[i] = h[b, :len(items[i]["full"])].clone()
        torch.save(H, cache)
        print(f"frozen pass over {len(items)} sequences: {time.time()-t0:.0f}s (cached)", flush=True)

    Wd = W[digit_ids]
    train_idx = list(range(args.n_train))
    eval_idx = list(range(args.n_train, len(items)))

    # writer
    Xtr = torch.cat([H[i][:len(items[i]["prompt"])] for i in train_idx])
    ytr = torch.cat([torch.tensor([1.0 if f else 0.0 for f in
                                   digit_flags(tok, items[i]["prompt"])]) for i in train_idx])
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    head = torch.nn.Linear(W.shape[1], 1)
    pos_weight = torch.tensor([(len(ytr) - ytr.sum()) / ytr.sum().clamp(min=1)])
    opt = torch.optim.AdamW(head.parameters(), lr=0.05, weight_decay=1e-3)
    for _ in range(300):
        opt.zero_grad()
        torch.nn.functional.binary_cross_entropy_with_logits(
            head((Xtr - mu) / sd).squeeze(-1), ytr, pos_weight=pos_weight).backward()
        opt.step()

    def tape_for(i: int) -> list[str]:
        p = head((H[i][:len(items[i]["prompt"])] - mu) / sd).squeeze(-1).sigmoid()
        return tape_from_flags(tok, items[i]["prompt"], [bool(v > 0.5) for v in p.tolist()])

    kept = []
    for i in train_idx:
        red = reduce_tape(tape_for(i))
        if red is not None and red == items[i]["answer"]:
            kept.append((i, red))
    print(f"writer+reducer correct on {len(kept)}/{len(train_idx)} train items", flush=True)

    L = max(len(items[i]["digits"]) for i, _ in kept)
    hv = torch.zeros(len(kept), L, W.shape[1])
    dg = torch.full((len(kept), L), 0, dtype=torch.long)
    tg = torch.full((len(kept), L), -100, dtype=torch.long)
    for r, (i, _) in enumerate(kept):
        a = H[i][len(items[i]["prompt"]):]
        hv[r, : a.shape[0]] = a
        dg[r, : len(items[i]["digits"])] = torch.tensor(items[i]["digits"])
        tg[r, : len(items[i]["digits"])] = torch.tensor(items[i]["digits"])

    reader = SymbolReader(W.shape[1], max_pos=6)
    opt_r = torch.optim.AdamW(reader.parameters(), lr=3e-3, weight_decay=1e-6)
    t0 = time.time()
    loss = None
    for step in range(args.steps):
        opt_r.zero_grad()
        v = reader(dg, L)
        logits = (hv + v) @ Wd.T
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 10), tg.reshape(-1),
                                                ignore_index=-100)
        loss.backward()
        opt_r.step()
        if (step + 1) % 200 == 0:
            print(f"  step {step+1}: CE {loss.item():.4f} · {time.time()-t0:.1f}s", flush=True)

    def scored(i: int, use_reader: bool) -> bool:
        hv_i = H[i][len(items[i]["prompt"]):]
        logits = hv_i @ Wd.T
        if use_reader:
            v = reader(torch.tensor([items[i]["digits"]]), hv_i.shape[0])[0]
            logits = logits + v @ Wd.T
        return [int(x) for x in logits.argmax(-1)] == items[i]["digits"]

    valid = [i for i in eval_idx if reduce_tape(tape_for(i)) is not None]
    base_ok = sum(scored(i, False) for i in valid)
    read_ok = sum(scored(i, True) for i in valid)
    print(f"exact (teacher-forced, 10-way argmax): base {base_ok}/{len(valid)} · "
          f"reader {read_ok}/{len(valid)}", flush=True)

    def generate(i: int, use_reader: bool, max_new: int = 6) -> str:
        assert model is not None, "generation needs the model (delete the cache to redo)"
        theta = float(model.cfg.rope_theta)
        ids = list(items[i]["prompt"])
        hd = model.blocks[0].d // model.blocks[0].nh
        dt = next(model.parameters()).dtype
        n = len(ids) + max_new
        c = {"n": 0,
             "K": [torch.empty((1, b.nkv, n, hd), dtype=dt) for b in model.blocks],
             "V": [torch.empty((1, b.nkv, n, hd), dtype=dt) for b in model.blocks]}
        dig = items[i]["digits"]
        with torch.inference_mode():
            logits = model_io._kv_step(model, torch.tensor([ids]), c, theta)
            out: list[int] = []
            for t in range(min(max_new, len(dig))):
                if use_reader:
                    logits = logits + (W @ reader.step(dig[t] if t < len(dig) else 0, t))
                nxt = int(logits.argmax())
                if nxt in (fmt.ime, fmt.bos):
                    break
                out.append(nxt)
                logits = model_io._kv_step(model, torch.tensor([[nxt]]), c, theta)
        return tok.decode(out, skip_special_tokens=True).strip()

    def num_in(text: str) -> str:
        nums = re.findall(r"-?\d+", text)
        return nums[-1] if nums else ""

    gens = []
    if model is not None:
        for i in valid[: args.gen_eval]:
            bt, rt = generate(i, False), generate(i, True)
            gens.append({"goal": items[i]["goal"], "answer": items[i]["answer"],
                         "base": bt, "reader": rt,
                         "base_ok": num_in(bt) == items[i]["answer"],
                         "reader_ok": num_in(rt) == items[i]["answer"]})
            print(f"  {items[i]['goal']!r}\n     base={bt!r} reader={rt!r} "
                  f"(expected {items[i]['answer']})", flush=True)

    res = {"n_train": args.n_train, "n_eval": len(valid), "max_digits": L,
           "ce": float(loss.item()), "exact_base": base_ok, "exact_reader": read_ok,
           "gen_base_ok": sum(g["base_ok"] for g in gens),
           "gen_reader_ok": sum(g["reader_ok"] for g in gens), "gen": gens}
    out = Path(args.out) if args.out else ROOT / ".tmp" / "tape-digits2.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "gen"}, ensure_ascii=False), flush=True)
    print("wrote", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
