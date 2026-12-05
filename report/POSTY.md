# Posty do pokazania kolegom

Cztery posty: LinkedIn (dłuższy), X (wątek), Discord cz. 1 (skąd się to wzięło)
i Discord cz. 2 (wyniki, badanie, architektura). Każdy jest samodzielny.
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

## POST 3 — Discord cz. 1: skąd się to wzięło (≈1 100 znaków)

**Skąd się to wzięło: papier, który wstrzykuje wynik w model**

Wpadł mi papier *A Tool in the Forward Pass* (arXiv 2611.00783, Univ. Passau + IT:U Austria). Teza: wołanie narzędzia przez generowany tekst to narzut — model musi wypisać token po tokenie cały JSON, zanim w ogóle zacznie się liczyć.

Ich alternatywa: zamiast generować, **wstrzyknąć wynik w forward pass**.
• **writer** czyta hidden states modelu i wypisuje krótką symboliczną taśmę (np. operandy),
• **moduł taśmowy** — osobno trenowany, potem zamrożony, ~64k parametrów — redukuje taśmę do jednego symbolu,
• **reader** zamienia ten symbol na wektor i dodaje do stanu na ostatniej pozycji promptu.

Testowali na `gemma-3-1b-it`: arytmetyka mod 10 i BBH „tracking shuffled objects". Na śledzeniu 750/750 poprawnych, przy ~1/10 czasu kernelowego vs wywołanie narzędzia. Sami zaznaczają ograniczenia: tasiemce, **jeden symbol** na wyjściu i nierozwiązany problem „kiedy w ogóle działać".

Mamy Slayera 1.10 Instruct i 18 zadań z prawdziwymi narzędziami — sprawdziłem, czy to działa na polskim 1B. Liczby w następnym poście.

---

## POST 4 — Discord cz. 2: wyniki, badanie, architektura (≈1 550 znaków)

**Slayer 1B + taśma: co wyszło i jak to zbudowane**

**Setup.** `Slayer1B-1.10-Instruct-30.11` (4,00 GiB, sha256 zgodny z kartą), CPU 8 wątków, fp32, ~5,3 s/token. Zadania z repo `slayer-tool-world` (ChatML + Hermes tools, host waliduje wywołania).

**Architektura** (host zamrożony, bez danych treningowych Fabryki):
```
prompt → hidden states (po lnf)
  → writer : liniowy head per-token, etykiety = taśma     (uczony)
  → reducer: exact code na taśmie (Decimal)                (kod, wariant "swap" z papieru)
  → reader : MLP na cyfrach + pozycji → wektor 2048        (uczony)
  → inject : + wektor w stan (ostatnia pozycja promptu / per pozycja odpowiedzi)
```

**Wyniki:**
```
writer, 3 szablony x 50 held-out    96–100%  (kontrola z przemieszaniem: 0%)
exact code na poprawnej taśmie      7/7 zadań
reader, jeden symbol (mod 0–12)     0,0% → 97,5%   (39/40)
bramka "taśma vs odpowiedź wprost"  98,3%         (57/58, 6-fold CV)
reader, wielocyfrowe: wartość       2/40
reader, wielocyfrowe: cyfry         40/40, generacja 4/4
pct end-to-end: taśma vs calc       24,4 s vs 682 s  (3 vs 48 tokenów)
```

**Co z tego wynika.** Mechanizm działa, ale zysk jest operacyjny, nie poznawczy: znika dekodowanie JSON-a (u mnie 64% generowanych tokenów), a wynik i tak liczy kod. Przy odpowiedziach wielocyfrowych reader musi dostawać **cyfry**, nie wartość — inaczej uczy się tabeli (GRU: CE 0,008 na treningu, 2/40 na held-out), bo funkcja cyfr wyniku jest piłokształtna.

Kod, skrypty i surowe JSON-y: github.com/PiotrStyla/slayer-tool-world (`report/`, `results/`)
