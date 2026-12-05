"""Gate probe: can a linear head on Slayer's last-position state decide "compute with a tape" vs "answer directly"?

The paper calls this the main open problem ("deciding when to act"). Here it is a
feasibility probe on the repo's tasks plus synthetic arithmetic, not a validated gate.

    python _gate.py
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from app.engine import SYSTEM_PROMPT  # noqa: E402
from app.tasks import TASKS, tool_specs  # noqa: E402

# tasks whose answer is a bounded computation (the tape's job)
COMPUTE_TASKS = {"pct", "eur", "multi", "shops", "price", "chf", "afford"}

EXTRA_NEGATIVE = [
    "Zaplanuj mi weekend w Krakowie.",
    "Napisz krótki wiersz o jesieni.",
    "Kim jesteś i na jakim modelu działasz?",
    "Co to jest fotosynteza?",
    "Podsumuj w trzech zdaniach, czym jest inflacja.",
    "Wypisz 5 pomysłów na prezent dla dziecka.",
    "Jaka jest stolica Australii?",
    "Przetłumacz na angielski: idę do sklepu.",
    "Podaj przepis na naleśniki w 4 krokach.",
    "Jaki jest sens życia? Odpowiedz jednym zdaniem.",
    "Wymień trzy zalety jazdy rowerem.",
    "Napisz e-mail z przeprosinami do sąsiada.",
    "Zdefiniuj pojęcie „kontrast” w fotografii.",
]

EXTRA_POSITIVE = [
    "Ile to {}% z {}?",
    "Jaka jest reszta z dzielenia {} przez {}?",
    "Ile to {} razy {}?",
]


def synth(rng: random.Random) -> list[tuple[str, bool]]:
    out = []
    for _ in range(8):
        out.append((f"Ile to {rng.randint(2, 95)}% z {rng.randint(2, 90) * 100}? Podaj samą liczbę.", True))
    for _ in range(8):
        out.append((f"Jaka jest reszta z dzielenia {rng.randint(1000, 9999)} przez "
                    f"{rng.randint(3, 13)}? Podaj samą liczbę.", True))
    for _ in range(8):
        out.append((f"Ile to {rng.randint(12, 99)} razy {rng.randint(12, 99)}? Podaj samą liczbę.", True))
    return out


def main() -> int:
    model_dir = str(ROOT / "models" / "slayer")
    sys.path.insert(0, model_dir)
    import chatfmt
    import load_slayer
    from tokenizers import Tokenizer

    torch.set_num_threads(8)
    tok = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
    fmt = chatfmt.Fmt(tok)

    rng = random.Random(5)
    rows: list[dict] = []
    for task in TASKS:
        rows.append({"goal": task.goal, "tools": tool_specs(task),
                     "compute": task.id in COMPUTE_TASKS, "src": f"task:{task.id}"})
    for g in EXTRA_NEGATIVE:
        rows.append({"goal": g, "tools": [], "compute": False, "src": "extra:neg"})
    for g in EXTRA_POSITIVE:
        rows.append({"goal": g.format(rng.randint(2, 95), rng.randint(2, 90) * 100),
                     "tools": [], "compute": True, "src": "extra:pos"})
    for goal, comp in synth(rng):
        rows.append({"goal": goal, "tools": [], "compute": comp, "src": "synth"})

    model = load_slayer.load(model_dir)
    W = model.head.weight.detach()
    cap: dict = {}
    model.lnf.register_forward_hook(lambda m, i, o: cap.__setitem__("h", o.detach()))

    for r in rows:
        r["ids"] = fmt.prompt_ids([{"role": "system", "content": SYSTEM_PROMPT},
                                   {"role": "user", "content": r["goal"]}], r["tools"])
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["ids"]))
    H = torch.zeros(len(rows), W.shape[1])
    t0 = time.time()
    for s in range(0, len(order), 16):
        idxs = order[s:s + 16]
        width = max(len(rows[i]["ids"]) for i in idxs)
        pad = [rows[i]["ids"] + [0] * (width - len(rows[i]["ids"])) for i in idxs]
        with torch.inference_mode():
            model(torch.tensor(pad))
        h = cap["h"]
        for b, i in enumerate(idxs):
            H[i] = h[b, len(rows[i]["ids"]) - 1]
    print(f"{len(rows)} prompts in {time.time()-t0:.0f}s · "
          f"{sum(r['compute'] for r in rows)} compute / {sum(not r['compute'] for r in rows)} direct", flush=True)

    X = H / H.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    y = torch.tensor([1.0 if r["compute"] else 0.0 for r in rows])

    # 6-fold CV, grouped so synthetic variants do not leak across folds
    folds = list(range(len(rows)))
    random.Random(0).shuffle(folds)
    hit = 0
    preds = torch.zeros(len(rows))
    for f in range(6):
        test = folds[f::6]
        train = [i for i in folds if i not in test]
        w = torch.zeros(W.shape[1], requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                X[train] @ w + b, y[train]) + 1e-3 * (w ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            p = torch.sigmoid(X[test] @ w + b)
        preds[test] = p
        hit += int(((p > 0.5).float() == y[test]).sum())
    print(f"gate 6-fold CV accuracy: {hit}/{len(rows)} = {hit/len(rows):.1%}", flush=True)

    bad = [(rows[i]["src"], rows[i]["goal"][:60], bool(y[i]), float(preds[i]))
           for i in range(len(rows)) if (preds[i] > 0.5) != (y[i] > 0.5)]
    for src, goal, want, p in bad:
        print(f"  miss {src:<12} want={int(want)} p={p:.2f}  {goal!r}", flush=True)

    res = {"n": len(rows), "cv_accuracy": hit / len(rows),
           "misses": [{"src": s, "goal": g, "want": int(w), "p": p} for s, g, w, p in bad]}
    out = ROOT / ".tmp" / "gate.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
