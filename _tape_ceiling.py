"""Tape ceiling: what every tape-able task scores if the tape is right and the reduction is exact.

This is the paper's "swap" check in local form: replace the model's arithmetic with
exact code on a hand-built tape, then run the repo's own checkers. No model, no GPU.

    python _tape_ceiling.py
"""
from __future__ import annotations

import re
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from app.tasks import TASKS_BY_ID  # noqa: E402
from app.world import FX_TABLE, World  # noqa: E402

EUR = FX_TABLE["EUR"]
CHF = FX_TABLE["CHF"]


def zl(x: Decimal) -> str:
    s = f"{x.quantize(Decimal('0.01')):.2f}".replace(".", ",")
    return f"{s} zł"


def tape_pct(goal: str) -> str:
    a, b = re.search(r"(\d+)% z (\d+)", goal).groups()
    return str(Decimal(a) * Decimal(b) / 100)


def tape_eur(goal: str) -> str:
    n = re.search(r"(\d+) EUR", goal).group(1)
    return zl(Decimal(n) * EUR)


def tape_multi(goal: str) -> str:
    n, p = re.search(r"(\d+) sztuk\w* po (\d+) EUR", goal).groups()
    return zl(Decimal(n) * Decimal(p) * EUR)


def tape_shops(goal: str) -> str:
    a, b = re.search(r"Sklep A: (\d+) zł\. Sklep B: (\d+) EUR", goal).groups()
    b_pln = Decimal(b) * EUR
    diff = abs(b_pln - Decimal(a)).quantize(Decimal("0.01"))
    return f"Sklep A jest tańszy o {str(diff).replace('.', ',')} zł ({a} zł wobec {b_pln} zł)"


def tape_chf(goal: str) -> str:
    return zl(CHF)


def tape_afford(goal: str) -> str:
    budget = Decimal(re.search(r"Mam (\d+) zł", goal).group(1))
    n, p = re.search(r"(\d+) sztuk\w* po (\d+) EUR", goal).groups()
    total = Decimal(n) * Decimal(p) * EUR
    return f"Nie, brakuje {str((total - budget).quantize(Decimal('0.01'))).replace('.', ',')} zł ({total} zł > {budget} zł)"


TAPES = {"pct": tape_pct, "eur": tape_eur, "multi": tape_multi, "shops": tape_shops,
         "price": tape_eur, "chf": tape_chf, "afford": tape_afford}


def main() -> int:
    print(f"{'task':<10}{'tape answer':<64}{'check'}")
    ok = 0
    for tid, fn in TAPES.items():
        task = TASKS_BY_ID[tid]
        answer = fn(task.goal)
        passed, reason = task.check([], World(notes=list(task.seed_notes)), answer)
        ok += passed
        print(f"{tid:<10}{answer[:62]:<64}{'PASS' if passed else 'fail: ' + reason}")
    print(f"\nexact code on a correct tape: {ok}/{len(TAPES)} tasks pass")
    return 0 if ok == len(TAPES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
