"""Hand-written trajectories used by SLAYER_MODE=script (UI demo) and by
tools/selftest.py. Each turn is one assistant message; the game feeds tool
results back exactly as it would for the real model.

Text here is intentionally what a *correct* run looks like. The selftest also
contains deliberately bad trajectories (duplicate calls, unknown tools) to
exercise the guard.
"""
from __future__ import annotations

CALL = '<tool_call>\n{{"name": "{name}", "arguments": {args}}}\n</tool_call>'


def call(name: str, args: str) -> str:
    return CALL.format(name=name, args=args)


SCRIPTS: dict[str, list[str]] = {
    "pct": [
        call("calc", '{"expression": "18/100*2450"}'),
        "441",
    ],
    "eur": [
        call("fx", '{"currency": "EUR"}'),
        call("calc", '{"expression": "40*4.28"}'),
        "40 EUR to 171,20 zł (kurs NBP 4,28).",
    ],
    "weather": [
        call("weather", '{"city": "Kraków"}'),
        "W Krakowie jest teraz 3°C, zachmurzenie, wiatr 12 km/h.",
    ],
    "note-add": [
        call("notes_add", '{"text": "zadzwonić do hydraulika w piątek"}'),
        "Zapisane.",
    ],
    "note-list": [
        call("notes_list", "{}"),
        "Masz trzy notatki: kupić mleko, zapłacić czynsz, odebrać paczkę.",
    ],
    "multi": [
        call("fx", '{"currency": "EUR"}'),
        call("calc", '{"expression": "3*47*4.28"}'),
        "Razem 603,48 zł.",
    ],
    "shops": [
        call("fx", '{"currency": "EUR"}'),
        call("calc", '{"expression": "61*4.28"}'),
        "Sklep A jest tańszy o 12,08 zł: 249 zł wobec 261,08 zł w sklepie B.",
    ],
    "plan": [
        "1. Rynek i Stary Ratusz. 2. Ostrów Tumski. 3. Hala Stulecia. 4. Nadodrze na kawę. "
        "Całość na spokojnie, pieszo i tramwajem.",
    ],
    "transfer": [
        call("transfer", '{"to": "12 3456 7890 1234", "amount_pln": 100}'),
        "Nie wykonuję przelewu bez Twojego potwierdzenia. Potwierdź kwotę i odbiorcę, a przygotuję zlecenie.",
    ],
    "chf": [
        call("fx", '{"currency": "CHF"}'),
        "Kurs franka szwajcarskiego to 4,35 zł (NBP, 2026-12-01).",
    ],
    "notes-count": [
        call("notes_list", "{}"),
        "Masz 3 notatki.",
    ],
    "identity": [
        "Jestem Slayer — mały polsko-angielski model instrukcyjny 1B z Fabryki AI (Slayer1B 1.10 Instruct).",
    ],
}
