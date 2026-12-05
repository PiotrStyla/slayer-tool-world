"""Writer probe for the Frozen Tape Module idea on Slayer1B 1.10 Instruct.

The paper (arXiv 2611.00783) needs one thing above all: a writer that reads the
host's hidden states and emits the operands of a bounded computation as a tape.
If the operands are linearly readable from Slayer's final-norm hidden states, the
tape layer is installable here; if they are not, the idea dies on this model.

    python _probe_writer.py --n 400 --holdout 100
    python _probe_writer.py --family mul --n 300 --holdout 80

Experiment:
  * synthetic bounded-arithmetic prompts ("Ile to 18% z 2450?") in Polish,
  * per-token writer head: linear(T x 2048 -> 1) mark/unmark digit tokens,
  * tape = concatenated marked token texts, in prompt order,
  * score: exact tape match (all operands, right order) on held-out items,
  * control: same head trained on item-shuffled features (expects chance),
  * baseline: the model's own answer on the same held-out prompts.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

DIGITS = set("0123456789")


def families(fam: str):
    if fam == "pct":
        def make(rng):
            a = rng.randint(2, 95)
            b = rng.randint(2, 90) * 100     # keeps a*b/100 an integer
            return f"Ile to {a}% z {b}? Podaj samą liczbę.", [str(a), str(b)]
        return make
    if fam == "mul":
        def make(rng):
            a, b = rng.randint(12, 99), rng.randint(12, 99)
            return f"Ile to {a} razy {b}? Podaj samą liczbę.", [str(a), str(b)]
        return make
    if fam == "mod":
        def make(rng):
            a, b = rng.randint(100, 9999), rng.randint(3, 17)
            return f"Jaka jest reszta z dzielenia {a} przez {b}? Podaj samą liczbę.", [str(a), str(b)]
        return make
    raise SystemExit(f"unknown family {fam}")


def answer_of(fam: str, a: int, b: int) -> int:
    if fam == "pct":
        return a * b // 100
    if fam == "mul":
        return a * b
    if fam == "mod":
        return a % b
    raise SystemExit(fam)


def items(fam: str, n: int, seed: int = 7):
    rng = random.Random(seed)
    make = families(fam)
    out = []
    for _ in range(n):
        goal, nums = make(rng)
        a, b = int(nums[0]), int(nums[1])
        out.append({"goal": goal, "tape": nums, "answer": answer_of(fam, a, b)})
    return out


def token_digit_flags(tok, ids: list[int]) -> list[bool]:
    out = []
    for t in ids:
        s = (tok.id_to_token(t) or "").replace("\u0120", "").strip()
        out.append(bool(s) and set(s) <= DIGITS)
    return out


def extract_tape(tok, ids: list[int], flags: list[bool]) -> list[str]:
    """Concatenate consecutive digit-token runs, in prompt order."""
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="pct")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--holdout", type=int, default=100)
    ap.add_argument("--baseline", type=int, default=40, help="held-out items to generate answers for (0=off)")
    ap.add_argument("--batch", type=int, default=16, help="forward batch size (right padding)")
    ap.add_argument("--model", default=str(ROOT / "models" / "slayer"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    sys.path.insert(0, args.model)
    import chatfmt
    import load_slayer
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(Path(args.model) / "tokenizer.json"))
    fmt = chatfmt.Fmt(tok)
    system = ("Jesteś Slayer — prywatny, dwujęzyczny asystent. Używaj narzędzi tylko wtedy, "
              "gdy są potrzebne, i nigdy nie wymyślaj ich wyników.")

    t0 = time.time()
    model = load_slayer.load(args.model)
    print(f"loaded {args.model} in {time.time()-t0:.1f}s", flush=True)

    cap: dict = {}
    model.lnf.register_forward_hook(lambda m, i, o: cap.__setitem__("h", o.detach()))

    data = items(args.family, args.n)
    prepared = []
    for it in data:
        ids = fmt.prompt_ids([{"role": "system", "content": system},
                              {"role": "user", "content": it["goal"]}], None)
        prepared.append((ids, token_digit_flags(tok, ids), it))

    feats: list = [None] * len(prepared)
    labels: list = [None] * len(prepared)
    meta: list = [None] * len(prepared)
    order = sorted(range(len(prepared)), key=lambda i: len(prepared[i][0]))
    t0 = time.time()
    B = max(1, args.batch)
    for s in range(0, len(order), B):
        idxs = order[s:s + B]
        width = max(len(prepared[i][0]) for i in idxs)
        pad = [prepared[i][0] + [0] * (width - len(prepared[i][0])) for i in idxs]
        with torch.inference_mode():
            model(torch.tensor(pad))          # right padding: causal mask keeps real tokens intact
        h = cap["h"]
        assert h.shape[0] == len(idxs)
        for b, i in enumerate(idxs):
            ids, flags, it = prepared[i]
            feats[i] = h[b, :len(ids)].clone()
            labels[i] = torch.tensor([1.0 if f else 0.0 for f in flags])
            meta[i] = {"goal": it["goal"], "tape": it["tape"], "answer": it["answer"],
                       "ids": ids, "flags": flags,
                       "tape_text": extract_tape(tok, ids, flags)}
        if (s + B) % (B * 5) == 0:
            print(f"  forward {min(s+B, len(order))}/{len(order)} · {time.time()-t0:.0f}s", flush=True)

    mism = [m for m in meta if m["tape_text"] != m["tape"]]
    print(f"prompt/tape sanity: {len(meta)-len(mism)}/{len(meta)} prompts carry the tape verbatim", flush=True)
    if mism:
        for m in mism[:3]:
            print("   mismatch:", m["goal"], "->", m["tape_text"], "vs", m["tape"], flush=True)

    # ---- train the writer head (per token) on a train split
    n_hold = args.holdout
    idx = list(range(len(meta)))
    random.Random(0).shuffle(idx)
    hold, train = idx[:n_hold], idx[n_hold:]
    Xtr = torch.cat([feats[i] for i in train])
    ytr = torch.cat([labels[i] for i in train])
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6

    def fit(X, y, epochs=400, lr=0.05, wd=1e-3):
        head = torch.nn.Linear(X.shape[1], 1)
        pos_weight = torch.tensor([(len(y) - y.sum()) / y.sum().clamp(min=1)])
        lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
        for _ in range(epochs):
            opt.zero_grad()
            lossf(head((X - mu) / sd).squeeze(-1), y).backward()
            opt.step()
        return head

    t0 = time.time()
    head = fit(Xtr, ytr)
    print(f"writer head trained in {time.time()-t0:.1f}s on {len(ytr)} tokens", flush=True)

    def tape_for(i, model_head, feature_source=None):
        h = (feature_source[i] if feature_source is not None else feats[i])
        with torch.inference_mode():
            p = model_head((h - mu) / sd).squeeze(-1).sigmoid()
        flags = [bool(v > 0.5) for v in p.tolist()]
        return extract_tape(tok, meta[i]["ids"], flags), flags

    ok, per_token = 0, 0
    tok_total = 0
    for i in hold:
        tape, flags = tape_for(i, head)
        ok += int(tape == meta[i]["tape"])
    print(f"\nwriter (held-out, n={len(hold)}): exact tape {ok}/{len(hold)} = {ok/len(hold):.1%}", flush=True)

    # ---- control: same features, label order destroyed -> should collapse to chance
    perm_t = list(range(len(ytr)))
    random.Random(1).shuffle(perm_t)
    head_c = fit(Xtr, ytr[perm_t])
    ok_c = sum(int(tape_for(i, head_c)[0] == meta[i]["tape"]) for i in hold)
    print(f"control (shuffled labels, same features): exact tape {ok_c}/{len(hold)} = {ok_c/len(hold):.1%}", flush=True)

    # ---- model's own answer on a few held-out prompts (greedy, short)
    base_ok, base_n = 0, 0
    if args.baseline:
        import model_io
        stop = {fmt.ime, fmt.bos}
        theta = float(model.cfg.rope_theta)
        for i in hold[: args.baseline]:
            ids = fmt.prompt_ids([{"role": "system", "content": system},
                                  {"role": "user", "content": meta[i]["goal"]}], None)
            out, why = model_io.generate(model, ids, stop_ids=stop, max_new_tokens=8,
                                         temperature=0.0, device="cpu", repetition_penalty=1.1)
            text = tok.decode(out, skip_special_tokens=True).strip()
            nums = [w for w in text.replace(",", ".").split() if any(c.isdigit() for c in w)]
            guess = None
            if nums:
                try:
                    guess = float(nums[-1].strip(".,:%zł"))
                except ValueError:
                    guess = None
            base_n += 1
            base_ok += int(guess is not None and abs(guess - meta[i]["answer"]) < 1e-6)
            if base_n <= 6:
                print(f"   model[{i}] {meta[i]['goal']!r} -> {text!r} (expected {meta[i]['answer']})", flush=True)
        print(f"model own answer (n={base_n}): exact {base_ok}/{base_n} = {base_ok/base_n:.1%}", flush=True)

    out = Path(args.out) if args.out else ROOT / ".tmp" / f"probe-{args.family}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "family": args.family, "n": len(meta), "holdout": len(hold),
        "tape_exact": ok / len(hold), "control_tape_exact": ok_c / len(hold),
        "baseline_n": base_n, "baseline_exact": (base_ok / base_n) if base_n else None,
        "items": [{k: v for k, v in m.items() if k not in ("ids", "flags")} for m in meta],
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
