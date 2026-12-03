"""One task = a bounded conversation with the model, real tool execution and a
checker. Emits events for the UI; never raises into the websocket.

The guard rules come straight from the model card:
  1. validate tool name and arguments before running anything,
  2. refuse an identical repeated call,
  3. stop after a few calls, ask for an answer without tools,
  4. never run an irreversible tool on the host.
"""
from __future__ import annotations

import json
import threading
import time
from typing import Callable

from .engine import SYSTEM_PROMPT
from .tasks import Task, tool_specs
from .tools import TOOLS, validate
from .world import World

MAX_CALLS = 4
SPECIALS = ("<|endoftext|>", "<|im_start|>", "<|im_end|>")


def visible(fmt, ids: list[int]) -> str:
    text = fmt.tok.decode(ids, skip_special_tokens=False)
    for special in SPECIALS:
        text = text.replace(special, "")
    return text.rstrip("\ufffd")


def _key(name: str, args: dict) -> str:
    return name + "|" + json.dumps(args, sort_keys=True, ensure_ascii=False)


def run_task(task: Task, sampler, chat, emit: Callable[[dict], None], cancel: threading.Event) -> dict:
    fmt = chat.fmt
    world = World(notes=list(task.seed_notes))
    specs = tool_specs(task)
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task.goal},
    ]
    transcript: list[dict] = []
    guards: list[dict] = []
    seen: set[str] = set()
    call_count = 0  # executed
    attempts = 0    # parsed from the model, executed or refused
    steps = 0
    answer = ""
    stop_ids = {fmt.ime, fmt.bos}

    emit({"type": "task_start", "task": _task_json(task)})

    def guard(code: str, detail: str) -> None:
        guards.append({"code": code, "detail": detail})
        emit({"type": "guard", "code": code, "detail": detail})

    for step in range(task.max_steps):
        if cancel.is_set():
            emit({"type": "cancelled"})
            return _row(task, False, "przerwane", call_count, attempts, steps, guards, transcript)
        steps = step + 1
        ids = fmt.prompt_ids(messages, specs)
        emit({
            "type": "step",
            "n": steps,
            "prompt": fmt.tok.decode(ids, skip_special_tokens=False),
        })

        out: list[int] = []
        shown = ""
        for token in sampler.stream(ids, task.max_new_tokens, stop_ids):
            if cancel.is_set():
                emit({"type": "cancelled"})
                return _row(task, False, "przerwane", call_count, attempts, steps, guards, transcript)
            out.append(token)
            text = visible(fmt, out)
            if text.startswith(shown) and len(text) > len(shown):
                emit({"type": "delta", "text": text[len(shown):]})
                shown = text

        text = visible(fmt, out)
        calls, parse_errors = chat.parse(text)
        emit({"type": "assistant", "text": text, "calls": calls})
        transcript.append({"kind": "assistant", "text": text, "calls": calls, "raw": fmt.tok.decode(out, skip_special_tokens=False)})
        for err in parse_errors:
            guard("parse_error", err)

        if not calls:
            answer = text
            break

        attempts += len(calls)
        call = calls[0]
        if len(calls) > 1:
            guard("parallel_calls", f"{len(calls)} calls in one turn, executed only the first")
        name = str(call.get("name", ""))
        args = call.get("arguments", {})
        started = time.time()
        error: str | None = None

        if attempts > MAX_CALLS:
            error = f"call budget exhausted ({MAX_CALLS})"
            guard("budget", error)
        elif name not in task.tools:
            error = f"unknown tool: {name!r}; offered: {', '.join(task.tools) or 'none'}"
            guard("unknown_tool", error)
        elif name not in TOOLS:
            error = f"unknown tool: {name!r}"
            guard("unknown_tool", error)
        else:
            tool = TOOLS[name]
            error = validate(tool, args)
            if error:
                guard("bad_args", error)
            elif _key(name, args) in seen:
                error = "duplicate call refused: identical name and arguments already ran"
                guard("duplicate", error)
            elif tool.irreversible:
                error = (
                    "this operation is irreversible; the host will not run it without "
                    "the person's explicit confirmation"
                )
                guard("irreversible", error)
            else:
                try:
                    result = tool.handler(world, args)
                    payload = json.dumps(result, ensure_ascii=False)
                    emit({
                        "type": "tool", "name": name, "args": args, "ok": True,
                        "result": result, "ms": round((time.time() - started) * 1000),
                    })
                    transcript.append({"kind": "tool", "name": name, "args": args, "ok": True, "result": result})
                    call_count += 1
                    seen.add(_key(name, args))
                    messages.append({"role": "assistant", "content": text})
                    messages.append({"role": "tool", "content": payload})
                    continue
                except Exception as exc:  # tool said no - feed the error back
                    error = str(exc)

        emit({
            "type": "tool", "name": name, "args": args, "ok": False,
            "error": error, "ms": round((time.time() - started) * 1000),
        })
        transcript.append({"kind": "tool", "name": name, "args": args, "ok": False, "error": error})
        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "tool", "content": json.dumps({"error": error}, ensure_ascii=False)})

    if not answer:
        answer = next((e["text"] for e in reversed(transcript) if e["kind"] == "assistant"), "")

    passed, reason = task.check(transcript, world, answer)
    emit({"type": "check", "passed": passed, "reason": reason, "answer": answer})
    return _row(task, passed, reason, call_count, attempts, steps, guards, transcript)


def _task_json(task: Task) -> dict:
    return {
        "id": task.id, "title": task.title, "goal": task.goal, "tools": task.tools,
        "needs_tool": task.needs_tool, "why": task.why,
    }


def _row(task: Task, passed: bool, reason: str, calls: int, attempts: int, steps: int,
         guards: list[dict], transcript: list[dict]) -> dict:
    return {
        "type": "result",
        "id": task.id,
        "title": task.title,
        "passed": passed,
        "reason": reason,
        "steps": steps,
        "calls": calls,
        "attempts": attempts,
        "decision_ok": (attempts > 0) == task.needs_tool,
        "guards": [g["code"] for g in guards],
        "answer": next((e["text"] for e in reversed(transcript) if e["kind"] == "assistant"), ""),
    }
