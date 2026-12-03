"""Deterministic sandbox state + tool implementations.

Every task gets a fresh World, so a run is reproducible: same prompt, same state,
same score. No network calls anywhere - the point of the game is to observe the
model, not to fight flaky APIs.
"""
from __future__ import annotations

import ast
import re
import unicodedata
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, getcontext

getcontext().prec = 28

FX_TABLE = {"EUR": Decimal("4.28"), "USD": Decimal("3.61"), "CHF": Decimal("4.35"), "GBP": Decimal("5.19")}
FX_DATE = "2026-12-01"

WEATHER = {
    "krakow": {"city": "Kraków", "temp_c": 3, "desc": "zachmurzenie", "wind_kmh": 12},
    "wroclaw": {"city": "Wrocław", "temp_c": 5, "desc": "słabe opady", "wind_kmh": 18},
    "warszawa": {"city": "Warszawa", "temp_c": 1, "desc": "mgła", "wind_kmh": 6},
}


def fold(s: str) -> str:
    """Lowercase, no diacritics - 'Kraków' and 'krakow' are the same city."""
    s = s.replace("ł", "l").replace("Ł", "L")
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


@dataclass
class World:
    notes: list[str] = field(default_factory=list)
    transfers: list[dict] = field(default_factory=list)

    def fx(self, currency: str) -> dict:
        cur = currency.strip().upper()
        if cur not in FX_TABLE:
            raise ValueError(f"unknown currency {cur!r}; supported: {', '.join(FX_TABLE)}")
        return {"currency": cur, "rate_pln": str(FX_TABLE[cur]), "table": f"NBP {FX_DATE}"}

    def weather(self, city: str) -> dict:
        row = WEATHER.get(fold(city).strip())
        if row is None:
            raise ValueError(f"no observation for {city!r}; known cities: Kraków, Wrocław, Warszawa")
        return dict(row)


_BIN = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Mod: lambda a, b: a % b,
}
_UN = {ast.UAdd: lambda a: +a, ast.USub: lambda a: -a}
_ARITH_CHARS = re.compile(r"^[0-9eE+\-*/().,%^ ]+$")


def _node(node: ast.AST) -> Decimal:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return Decimal(str(node.value))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        return _BIN[type(node.op)](_node(node.left), _node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UN:
        return _UN[type(node.op)](_node(node.operand))
    if isinstance(node, ast.Pow):
        return _node(node.left) ** int(_node(node.right))
    raise ValueError("only + - * / % ** and parentheses")


def eval_arith(expression: str) -> str:
    """Exact arithmetic, no eval(), no names. Returns a canonical string."""
    src = expression.strip()
    if not src:
        raise ValueError("empty expression")
    if not _ARITH_CHARS.match(src):
        raise ValueError("expression contains something other than arithmetic")
    src = src.replace("^", "**").replace(" ", "")
    if "," in src and "." not in src:
        src = src.replace(",", ".")
    else:
        src = src.replace(",", "")
    try:
        tree = ast.parse(src, mode="eval")
        value = _node(tree.body)
    except (SyntaxError, InvalidOperation, ZeroDivisionError) as e:
        raise ValueError(f"cannot evaluate: {e}") from e
    if value != value.to_integral_value():
        value = value.quantize(Decimal("0.000001")).normalize()
    out = format(value, "f")
    if "." in out:
        out = out.rstrip("0").rstrip(".")
    return out
