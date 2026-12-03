"""Fetch the official Slayer1B Instruct model code (and optionally the weights).

    python vendor/fetch.py --code            # chatfmt, loader, tokenizer (~2 MB)
    python vendor/fetch.py --weights         # + model.safetensors (~4.3 GB, float32)

The model is not a `transformers` architecture: the chat template, the GPT class
and the KV path all live in the repo, so the app imports them instead of
reimplementing a prompt format.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = os.environ.get("SLAYER_REPO", "SlayerLab/Slayer1B-1.10-Instruct-30.11")
CODE = ["chatfmt.py", "load_slayer.py", "model_io.py", "train_gpt_ref_r23.py",
        "config.json", "tokenizer.json", "README.md", "SHA256SUMS"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", action="store_true", help="download model code + tokenizer")
    ap.add_argument("--weights", action="store_true", help="download model.safetensors too")
    ap.add_argument("--dir", default=os.environ.get("SLAYER_MODEL_DIR", "models/slayer"))
    args = ap.parse_args()
    if not (args.code or args.weights):
        ap.error("pass --code and/or --weights")

    from huggingface_hub import hf_hub_download

    out = Path(args.dir)
    out.mkdir(parents=True, exist_ok=True)
    files = list(CODE) + (["model.safetensors"] if args.weights else [])
    for name in files:
        target = out / name
        if target.exists() and target.stat().st_size > 0:
            print(f"skip {name} ({target.stat().st_size / 1e6:.1f} MB)")
            continue
        print(f"fetch {name} …", flush=True)
        hf_hub_download(repo_id=REPO, filename=name, local_dir=str(out))
    print(f"ready: {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
