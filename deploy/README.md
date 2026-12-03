# Deploy

Model: `SlayerLab/Slayer1B-1.10-Instruct-30.11`, float32 weights (4.3 GB), bf16 in
VRAM on GPU ≈ 2.2 GB. **Nie ma tu llama.cpp ani GGUF** — architektura
(`value_residual` + `qk_norm`) jest obsługiwana wyłącznie przez kod z repo modelu,
więc kontener uruchamia PyTorch. Żadnej konwersji nie trzeba robić.

## 1. Obraz

```bash
docker build -f deploy/Dockerfile -t ghcr.io/<user>/slayer-tool-world:latest .
docker push ghcr.io/<user>/slayer-tool-world:latest
```

Start kontenera pobiera kod + wagi do `/models/slayer` (idempotentnie) i podnosi
`uvicorn` na porcie 8000. Pierwszy start = ~4.3 GB transferu, potem volume.

## 2. Template na Runpod

`deploy/runpod-template.json` to gotowe body `create-template` (REST v2 /
MCP `create-template`). Podmień `image` na swoją.

```bash
# przez MCP
mcp__runpod_create_template --body @deploy/runpod-template.json
# albo REST
curl -sS https://api.runpod.io/v2/templates -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H 'Content-Type: application/json' -d @deploy/runpod-template.json
```

Template: 40 GB dysku kontenera, port `8000/http`, Jupyter i SSH wyłączone,
`allowedCudaVersions` 12.4/12.8 (obraz jest cu124).

## 3. Pod z GPU

- VRAM: ≥ 8 GB wystarczy (bf16 ≈ 2.2 GB + KV cache), wygodnie 16–24 GB.
- Do demo bez volume: dysk kontenera 40 GB i ponowne pobieranie wag po restarcie.
- Z volume: utwórz network volume ≥ 20 GB, podmontuj pod `/models` i wskaż
  `SLAYER_MODEL_DIR=/models/slayer` — wagi przeżywają restart i drugi pod.

Port 8000 jest publiczny po wystawieniu HTTP; appka nie ma logowania, więc nie
zostawiaj jej otwartej bez proxy, jeśli nie chcesz publicznego demo.

## 4. Bez GPU (demo UI)

```bash
SLAYER_MODE=script uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Tryb `script` odtwarza nagrane trajektorie przez ten sam tokenizer i tę samą pętlę
gry — nadaje się na UI, nie na pomiar modelu. Karta w nagłówku mówi wprost
„skrypt, nie model”.
