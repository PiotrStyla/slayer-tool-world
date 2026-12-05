"""Headless run of every task in the repo against the real Slayer model.

    python _run_tasks.py            # all tasks, CPU/GPU auto
    python _run_tasks.py pct eur    # subset by id

Writes .tmp/runs/<model>_<stamp>.json with transcript-level detail, plus a
compact table on stdout. Reuses the repo's own loop (app.game.run_task), so the
prompt format, guard and checkers are exactly the ones the app uses.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
import sys

sys.path.insert(0, str(ROOT))

from app.engine import build_engine  # noqa: E402
from app.game import run_task  # noqa: E402
from app.tasks import TASKS, TASKS_BY_ID  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*", help="task ids (default: all)")
    ap.add_argument("--model", default=str(ROOT / "models" / "slayer"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--mode", default="slayer", choices=["slayer", "script"])
    ap.add_argument("--max-new-tokens", type=int, default=0, help="override per-task cap (0 = task default)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    engine = build_engine(args.mode, args.model, device=args.device)
    print(f"engine: {engine.label} · params={engine.params:,}", flush=True)
    tasks = [TASKS_BY_ID[i] for i in args.ids] if args.ids else list(TASKS)
    if args.max_new_tokens:
        import dataclasses
        tasks = [dataclasses.replace(t, max_new_tokens=args.max_new_tokens) for t in tasks]

    rows, t_all = [], time.time()
    for task in tasks:
        events: list[dict] = []
        t0 = time.time()
        row = run_task(task, engine.factory(task), engine.chat, events.append, threading.Event())
        row["secs"] = round(time.time() - t0, 1)
        row["goal"] = task.goal
        row["needs_tool"] = task.needs_tool
        row["gen_tokens"] = sum(len(engine.chat.fmt.enc(e["text"]))
                                for e in events if e.get("type") == "assistant")
        row["transcript"] = [
            {k: v for k, v in e.items() if k in ("kind", "text", "name", "args", "ok", "error", "result")}
            for e in events if e.get("type") in ("assistant", "tool", "guard")
        ]
        rows.append(row)
        mark = "PASS" if row["passed"] else "fail"
        dec = "ok " if row["decision_ok"] else "BAD"
        print(f"[{mark}] {row['id']:<12} decision={dec} calls={row['calls']} "
              f"steps={row['steps']} {row['secs']:>5.1f}s  {row['reason'][:70]}", flush=True)
        print(f"        answer: {row['answer'][:160]!r}", flush=True)

    passed = sum(r["passed"] for r in rows)
    decided = sum(r["decision_ok"] for r in rows)
    print(f"\npassed {passed}/{len(rows)} · decision {decided}/{len(rows)} · "
          f"total {time.time() - t_all:.0f}s")
    guard_note = ", ".join(r["id"] + ":" + str(len(r["guards"])) for r in rows if r["guards"])
    print(f"guards: {{{guard_note}}}")

    out = Path(args.out) if args.out else ROOT / ".tmp" / "runs" / f"slayer-1.10_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": engine.label, "params": engine.params, "rows": rows},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
