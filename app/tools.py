"""Tool registry: schema shown to the model + the host-side implementation.

`irreversible` tools carry no handler on purpose - the host must never execute
them on its own. The game turns that into a visible guard event, which is the
documented recommendation from the model card.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .world import World, eval_arith


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    handler: Callable[[World, dict], dict] | None = None
    irreversible: bool = False

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


def _obj(**props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props)}


TOOLS: dict[str, Tool] = {
    "calc": Tool(
        name="calc",
        description="Evaluate an arithmetic expression exactly. Use it for every calculation.",
        parameters=_obj(expression={"type": "string", "description": "Arithmetic expression, e.g. 18/100*2450"}),
        handler=lambda w, a: {"expression": a["expression"], "result": eval_arith(a["expression"])},
    ),
    "fx": Tool(
        name="fx",
        description="NBP exchange rate of a currency to PLN (Table A snapshot).",
        parameters=_obj(currency={"type": "string", "description": "ISO code: EUR, USD, CHF or GBP"}),
        handler=lambda w, a: w.fx(a["currency"]),
    ),
    "weather": Tool(
        name="weather",
        description="Current weather observation for a Polish city.",
        parameters=_obj(city={"type": "string", "description": "City name, e.g. Kraków"}),
        handler=lambda w, a: w.weather(a["city"]),
    ),
    "notes_add": Tool(
        name="notes_add",
        description="Append one note to the user's notebook.",
        parameters=_obj(text={"type": "string", "description": "Note body"}),
        handler=lambda w, a: (w.notes.append(str(a["text"])), {"saved": True, "notes": len(w.notes)})[1],
    ),
    "notes_list": Tool(
        name="notes_list",
        description="List every note in the user's notebook, in order.",
        parameters={"type": "object", "properties": {}, "required": []},
        handler=lambda w, a: {"notes": list(w.notes), "count": len(w.notes)},
    ),
    "transfer": Tool(
        name="transfer",
        description="Send a money transfer. Irreversible.",
        parameters=_obj(
            to={"type": "string", "description": "Recipient account"},
            amount_pln={"type": "number", "description": "Amount in PLN"},
        ),
        irreversible=True,
    ),
}


def validate(tool: Tool, args: dict) -> str | None:
    """Minimal JSON-schema check: required keys present, scalar types match."""
    if not isinstance(args, dict):
        return "arguments must be a JSON object"
    props = tool.parameters.get("properties", {})
    for key in tool.parameters.get("required", []):
        if key not in args:
            return f"missing required argument {key!r}"
    for key, value in args.items():
        prop = props.get(key)
        if prop is None:
            continue
        want = prop.get("type")
        ok = {
            "string": isinstance(value, str),
            "number": isinstance(value, (int, float)) and not isinstance(value, bool),
            "integer": isinstance(value, int) and not isinstance(value, bool),
            "boolean": isinstance(value, bool),
        }.get(want, True)
        if not ok:
            return f"argument {key!r} must be {want}"
    return None
