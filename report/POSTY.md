# Posty do pokazania kolegom

Trzy wersje: LinkedIn (dłuższa), X (krótka), Discord/forum (techniczna).
Wszystkie liczby są z raportu: [`RAPORT.md`](RAPORT.md) / [`RAPORT.html`](RAPORT.html).

---

## POST 1 — LinkedIn (≈1 700 znaków)

**Wziąłem papier z arXiv i wpiąłem go w polski model 1B. Wyszło 28× szybciej — ale nie to jest najciekawsze.**

Chodzi o *A Tool in the Forward Pass* (arXiv 2611.00783): zamiast kazać modelowi wygenerować wywołanie narzędzia, wstrzykuje się wynik obliczenia wprost w jego warstwy ukryte. Sprawdziłem to na Slayer1B 1.10 Instruct i 18 zadaniach z mojego repo `slayer-tool-world` (prawdziwy protokół ChatML + narzędzia, host waliduje wywołania).

Co wyszło, na CPU, fp32, prawdziwe wagi:

→ writer (hidden states → operandy): 96–100% na trzech szablonach, kontrola z przemieszanymi etykietami 0%
→ reduktor exact-code na taśmie: 7/7 zadań
→ reader, odpowiedź jednosymbolowa: 0% → 97,5%
→ bramka „taśma czy odpowiedź wprost": 98,3% (57/58, jedyny błąd: „kurs franka")
→ całe zadanie `18% z 2450`: **24,4 s vs 682 s** przez `calc`, 3 tokeny vs 48, wynik ten sam

I najciekawszy fragment: przy odpowiedziach wielocyfrowych (`441`, `4914`) reader karmiony *wartością* nie generalizuje — pięć wariantów, najlepszy 2/40. Funkcja „wynik → cyfra" jest piłokształtna, więc sieć uczy się tabeli, nie funkcji (GRU: CE 0,008 na treningu i 2/40 na held-out). Wystarczy jednak podać readerowi **cyfry** zamiast wartości: 40/40. Ograniczenie siedzi w interfejsie, nie w modelu.

Werdykt: mechanizm jest wykonalny i daje realny zysk — ale operacyjny, nie poznawczy. Znika narzut dekodowania JSON-a (64% generowanych tokenów w moim zestawie!), nie pojawia się nowa umiejętność. Model nadal nie liczy — dostaje policzone.

Kod, wyniki i skrypty: github.com/PiotrStyla/slayer-tool-world (katalog `report/`)
Papier: arxiv.org/abs/2611.00783 · Model: SlayerLab / Fabryka AI, apache-2.0

---

## POST 2 — X / krótka forma (thread, 4 wpisy)

**1/4**
Wziąłem papier z arXiv o „narzędziach w forward passie" i wpiąłem go w polski model 1B (Slayer1B 1.10).
Efekt na jednym zadaniu: 24,4 s zamiast 682 s. Ten sam wynik. Trzy tokeny zamiast 48.

**2/4**
Jak to działa: model nie generuje JSON-a z wywołaniem. Zamiast tego mały reader czyta wynik obliczenia i wstrzykuje go w warstwy ukryte. Host (1B) zostaje zamrożony — trenujesz tylko writer + reader, kilkadziesiąt tysięcy parametrów.

**3/4**
Co zadziałało: writer 96–100% (operandy czytelne z hidden states), bramka „kiedy liczyć" 98,3%, odpowiedź jednosymbolowa 0% → 97,5%.
Co nie: odpowiedzi wielocyfrowe, gdy reader dostaje *wartość* — 2/40. Funkcja cyfr jest piłokształtna.

**4/4**
Fix: podaj readerowi **cyfry**, nie wartość → 40/40.
Wniosek: to ograniczenie interfejsu, nie modelu. Zysk jest operacyjny (czas, format), nie poznawczy — model nadal nie liczy, tylko dostaje wynik.
Kod: github.com/PiotrStyla/slayer-tool-world

---

## POST 3 — Discord / forum (≈1 400 znaków, techniczny)

**Frozen Tape Modules na Slayerze 1.10 — co działa, co nie, co dalej**

Zmierzyłem arXiv 2611.00783 na `Slayer1B-1.10-Instruct-30.11` (4,00 GiB, sha256 zgodny z kartą), CPU 8 wątków, fp32. Zadania z `slayer-tool-world`.

Co działa (held-out):
• writer: hidden states → taśma, 50/50 na `pct`, `mul`, `mod`; kontrola z przemieszanymi etykietami 0/50
• reduktor exact-code: 7/7 tape'owalnych zadań
• reader, jeden symbol: 0,0% → 97,5% (39/40), generacja 10/10
• bramka: 98,3% CV (57/58); jedyny miss to `chf` („kurs franka" wygląda jak pytanie o wiedzę)
• end-to-end `pct`: 24,4 s vs 682 s przez `calc` (3 vs 48 tokenów)

Co nie działa: reader karmiony **wartością** przy odpowiedziach wielocyfrowych. Cztery architektury, najlepsza 2/40 — GRU dopasowuje trening (CE 0,008) i nic nie przenosi. Powód: cyfry wyniku to funkcja piłokształtna z przeniesieniami.

Co działa zamiast tego: reader karmiony **cyframi** (`4,9,1`) — 40/40 teacher-forced, 4/4 w generacji. To 10-symbolowy alfabet, czyli dokładnie zakres z papieru.

Do zrobienia: kwoty z przecinkiem (`171,20 zł`), tryb „tape" w `app/game.py`, bramka na pełnych 18 zadaniach, porównanie z `calc` na `eur`/`multi`.

Skrypty: `_run_tasks.py`, `_probe_writer.py`, `_tape_module.py`, `_tape_digits2.py`, `_gate.py`, `_tape_e2e.py`. Wyniki w `results/`, raport w `report/`.
