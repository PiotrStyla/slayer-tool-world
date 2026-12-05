# Slayer 1B + „taśma w forward passie" (arXiv 2611.00783) — co zmierzyłem

**Jedno zdanie:** praca o Frozen Tape Modules da się wpiąć w Slayer1B 1.10 Instruct i daje **28× krótszy czas zadania** (24,4 s vs 682 s) na tym samym CPU — ale nie uczy modelu liczyć, tylko wstrzykuje wynik policzony dokładnym kodem.

> **Uwaga o dwóch przebiegach.** W `README` repo jest tabela z przebiegu **6/12** (3.12.2026, A40, bf16, 12 zadań) — to zapis demo na Runpodzie, które zostało **wyłączone**: nie ma do niego linku ani zrzutów ekranu. Ten raport opiera się wyłącznie na pomiarach z **4.12.2026** (CPU, fp32), m.in. na sześciu tape'owalnych zadaniach: **3/6 zaliczonych, 6/6 decyzji**. Surowe JSON-y w [`results/`](../results/), każdy pomiar odtwarzalny lokalnie.

Wszystko poniżej jest zmierzone na prawdziwych wagach `SlayerLab/Slayer1B-1.10-Instruct-30.11`
(4,00 GiB, sha256 `0fbb2ad0…` zgodny z `ckpt_sha256` w karcie modelu), na CPU, na zadaniach
z repo [`slayer-tool-world`](https://github.com/PiotrStyla/slayer-tool-world).

---

## 1. Punkt wyjścia: repo działa lokalnie

```
-> 18/18 tasks passed, 18/18 decisions right
PARITY OK — game logic, guard and prompt format
```

Sprawdzone: checkery nie są tautologiami, wszystkie guardy (`duplicate`, `unknown_tool`,
`bad_args`, `parse_error`, `irreversible`, `budget`) oraz to, że prompt to dokładnie
protokół treningowy (`<|endoftext|><|im_start|>system` … `<tools>` … `<|im_start|>assistant\n`).

## 2. Ile kosztuje wywołanie narzędzia

| | prompt | tool-call | answer |
|---|---:|---:|---:|
| suma 18 zadań | 4 627 | **658 (64% generowanych)** | 365 |
| tylko `calc`/`fx` | — | **443 (43% generowanych)** | — |

Dwie trzecie tokenów, które model musi wygenerować, to tekst wywołań narzędzi.

## 3. Model na sześciu tape'owalnych zadaniach

| zadanie | wynik | decyzja | tokeny | czas | co poszło nie tak |
|---|---|---:|---:|---:|---|
| `pct` | ✅ | ok | 48 | 682 s | — (`18% z 2450 → 441`) |
| `eur` | ❌ | ok | 54 | 753 s | kurs podany jako kwota („4,28 zł") |
| `multi` | ❌ | ok | 106 | 1030 s | zgubił mnożnik (3 × 47 EUR) |
| `shops` | ❌ | ok | 164 | 242 s | bezsensowne wyrażenie, brak odpowiedzi |
| `price` | ✅ | ok | 108 | 104 s | — (171,20 zł) |
| `chf` | ✅ | ok | 59 | 50 s | — (4,35 zł) |

**3/6 zaliczone, 6/6 decyzji „narzędzie/bez narzędzia", 0 interwencji guarda**, łącznie
539 tokenów w 2862 s → **5,3 s na token**. Trzy porażki to błędy *rozumowania*, nie protokołu:
model dobrze decyduje i dobrze woła, a źle składa wynik.

## 4. Writer: czy operandy są w ogóle czytelne z hidden states

Liniowy head per-token (etykiety = taśmy), 150 promptów na szablon, 50 trzymanych na boki:

| rodzina | held-out | kontrola (przemieszane etykiety) |
|---|---:|---:|
| `pct` (`18% z 2450`) | 50/50 (batch 1), 48/50 (batch 16) | 0/50 |
| `mul` (`37 razy 64`) | 50/50 | 0/50 |
| `mod` (`reszta z 4871 przez 13`) | 50/50 | 0/50 |

Różnica 100% vs 96% na `pct` to szum fp32 przy batchowanym forwardzie (dwa tokeny na granicy
decyzyjnej), nie błąd ekstrakcji.

## 5. Sufit: exact code na poprawnej taśmie

```
pct 441 · eur 171,20 zł · multi 603,48 zł · shops taniej o 12,08 zł
price 171,20 zł · chf 4,35 zł · afford brakuje 103,48 zł
exact code on a correct tape: 7/7 tasks pass
```

Model zrobił 3/6; z poprawną taśmą i dokładnym kodem — 7/7. Cały dystans to *złożenie
obliczenia*, nie arytmetyka.

## 6. Reader: wstrzyknięcie wyniku do forward passu

### 6a. Jeden symbol (zakres z papieru) — działa

Rodzina `mod`, odpowiedź 0–12, jeden token. Reader: MLP (cechy Fouriera wyniku → 2048),
trenowany answer-token loss, host zamrożony.

```
writer+reducer: 160/160 poprawnych taśm
pierwszy token (argmax):  base 0,0%  →  reader 97,5%  (n=40)
pojedynczy symbol, 10 przykładów:    base 0/10 → reader 10/10
```

Bez taśmy model przepisuje cyfry dzielnej (`3226` → `3`); z taśmą podaje prawdziwą resztę.

### 6b. Wiele tokenów (`441`, `4914`) — pięć podejść

| reader | CE (trening) | exact, 40 held-out |
|---|---:|---:|
| stały bias na każdej pozycji | 4,43 | 0/40 |
| MLP + embedding pozycji | 1,90 | 1/40 |
| GRU sekwencyjny | **0,008** (zapamiętał) | 2/40 |
| klasyfikatory 10-klasowe per pozycja | 1,70 | 0/40 |
| **karmiony cyframi wyniku** | **~0** | **40/40** |

Wniosek: mapowanie „wartość liczbowa → wektor" **nie generalizuje** — funkcja cyfr wyniku
jest piłokształtna i skacze przy przeniesieniach, więc z 100 przykładów uczy się tabeli
(GRU: CE 0,008, ale 2/40). Gdy reader dostaje **ciąg cyfr** (a nie wartość), problem znika:
to 10-symbolowy alfabet, dokładnie jak w papierze.

## 7. Bramka: kiedy w ogóle uruchomić taśmę

Liniowy klasyfikator na `h_last`, 58 promptów w formacie treningowym (z blokami narzędzi):

```
34 compute / 24 direct
6-fold CV: 57/58 = 98,3%
jedyny błąd: „Jaki jest kurs franka szwajcarskiego?" (p=0,23)
```

Błąd sensowny: „kurs franka" wygląda jak pytanie o wiedzę, nie o obliczenie.

## 8. End-to-end na zadaniu `pct`

```
task: 'Ile to 18% z 2450? Podaj samą liczbę.'
  writer tape=['18', '2450']      (20,4 s, w tym forward 253 tokenów)
  reduced='441'
  generated='441'                 (3,9 s, 3 tokeny)
  checker: PASS
```

| ścieżka | czas | tokeny | wynik |
|---|---:|---:|---|
| narzędzie `calc` | 682 s | 48 | PASS |
| **taśma** | **24,4 s** | **3** | PASS |

**28× szybciej, 16× mniej tokenów, ten sam wynik** — i znika klasa błędów formatu wywołania.

---

## 9. Wniosek

- **Wykonalne:** writer + reduktor + reader + bramka działają na Slayerze; nic nie wymaga
  dostępu do danych treningowych Fabryki, host zostaje zamrożony.
- **Zysk:** latencja i niezawodność formatu, nie „inteligencja". Wynik nadal pochodzi z kodu;
  model dostaje go wstrzykniętego.
- **Warunek, którego papier nie omawia:** przy odpowiedziach wielocyfrowych reader musi
  dostawać cyfry, nie wartość.
- **Nietknięte:** kwoty z przecinkiem (`171,20 zł`), wpięcie w `app/game.py` jako tryb „tape",
  rozszerzenie bramki na wszystkie 18 zadań.

## 10. Odtworzenie

Skrypty pomocnicze leżą w katalogu głównym repo (prefiks `_` = analiza, nie część aplikacji).
Wymagają `vendor/py` na `PYTHONPATH` (patrz `requirements.txt` w `vendor/`) — albo własnego venv.

```bash
git clone https://github.com/PiotrStyla/slayer-tool-world && cd slayer-tool-world
python vendor/fetch.py --code --weights        # ~2 MB kodu + 4,0 GiB wag
SLAYER_MODE=script uvicorn app.main:app --port 8000   # demo bez GPU
python tools/selftest.py                       # 18/18 + guardy + paritet promptu
python _run_tasks.py pct eur multi shops price chf    # prawdziwy model (CPU)
python _tape_ceiling.py                                # 7/7 na poprawnej taśmie, exact code
python _probe_writer.py --family pct --n 150 --holdout 50
python _tape_module.py  --n-train 160 --n-eval 40      # jeden symbol
python _tape_digits2.py --n-train 100 --n-eval 40      # wiele tokenów, reader cyfrowy
python _gate.py                                        # bramka
python _tape_e2e.py                                    # 24,4 s vs 682 s
```

Wyniki w `results/`: `tasks-6.json`, `probe-*.json`, `tape-module.json`, `tape-digits2.json`,
`gate.json`, `tape-e2e-pct.json`.

*Pomiary: CPU 8 wątków, fp32, Slayer1B 1.10 Instruct (step 21450), grudzień 2026.*
