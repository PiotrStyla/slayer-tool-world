"""What a tool call costs in decode steps, per task (tokenizer only, no weights).

For each task's scripted correct trajectory: prompt tokens, tool-call tokens,
answer tokens. A tape layer can only replace the *bounded computation* calls
(calc/fx -> one number), so the table marks which calls are tape-replaceable.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from app.demo import SCRIPTS  # noqa: E402
from app.engine import SYSTEM_PROMPT  # noqa: E402
from app.tasks import TASKS, tool_specs  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

TAPE_TOOLS = {"calc", "fx"}

tok = Tokenizer.from_file(str(ROOT / "models" / "slayer" / "tokenizer.json"))
sys.path.insert(0, str(ROOT / "models" / "slayer"))
import chatfmt  # noqa: E402

fmt = chatfmt.Fmt(tok)

rows = []
for task in TASKS:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": task.goal}]
    prompt = len(fmt.prompt_ids(msgs, tool_specs(task)))
    call_toks = ans_toks = tape_calls = 0
    for turn in SCRIPTS[task.id]:
        n = len(fmt.enc(turn))
        if turn.startswith("<tool_call>"):
            call_toks += n
            tape_calls += int(any(f'"name": "{t}"' in turn for t in TAPE_TOOLS))
        else:
            ans_toks += n
    rows.append({
        "id": task.id, "prompt": prompt, "call": call_toks, "answer": ans_toks,
        "calls": sum(1 for t in SCRIPTS[task.id] if t.startswith("<tool_call>")),
        "tape_calls": tape_calls,
    })

print(f"{'task':<12}{'prompt':>7}{'tool-call':>10}{'answer':>7}{'calls':>6}{'tape-able':>10}")
for r in rows:
    print(f"{r['id']:<12}{r['prompt']:>7}{r['call']:>10}{r['answer']:>7}{r['calls']:>6}{r['tape_calls']:>10}")
tot_call = sum(r["call"] for r in rows)
tot_ans = sum(r["answer"] for r in rows)
tot_prompt = sum(r["prompt"] for r in rows)
gen = tot_call + tot_ans
print(f"\ntotals: prompt {tot_prompt} · tool-call {tot_call} ({tot_call/gen:.0%} of generated) · answer {tot_ans}")
tape = sum(r["call"] for r in rows if r["tape_calls"])
print(f"tool-call tokens on calc/fx calls (tape-replaceable): {tape} ({tape/gen:.0%} of generated tokens)")
