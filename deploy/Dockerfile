# Slayer Tool World - one container, one GPU, no conversion step.
#
# Any CUDA 12.4+ PyTorch image works; the model code is plain PyTorch, so there
# is no llama.cpp build and no GGUF here. Weights are fetched on first boot
# (~4.3 GB, float32) into SLAYER_MODEL_DIR, so mount a volume to keep them.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/hf \
    SLAYER_MODEL_DIR=/models/slayer \
    SLAYER_MODE=slayer \
    SLAYER_REPO=SlayerLab/Slayer1B-1.10-Instruct-30.11

WORKDIR /app
COPY requirements.txt ./
RUN pip install -r requirements.txt
COPY app ./app
COPY vendor ./vendor

EXPOSE 8000
CMD ["/bin/sh", "-c", "python vendor/fetch.py --code --weights && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
