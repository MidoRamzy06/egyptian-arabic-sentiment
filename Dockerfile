# Production image for the sentiment API + demo page (Render, or any Docker host):
#   docker build -t astd-sentiment . && docker run -p 7860:7860 astd-sentiment
# Serves the INT8 ONNX model with ONNX Runtime: no PyTorch, so the image is small and the
# process fits a 512 MB instance.
FROM python:3.13-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
WORKDIR /home/user/app

COPY --chown=user app/requirements.txt app/requirements.txt
RUN pip install --user -r app/requirements.txt

# Bake the model files into the image so a cold start doesn't wait for a download
ARG MODEL_ID=MidoRamzy06/camelbert-astd-sentiment
ENV MODEL_ID=${MODEL_ID} BACKEND=onnx NUM_THREADS=1
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('${MODEL_ID}', allow_patterns=['onnx/model_int8.onnx', 'tokenizer.json', 'config.json', 'astd_meta.json'])"

COPY --chown=user src/__init__.py src/text.py src/
COPY --chown=user app app

# Render provides $PORT; default 7860 elsewhere
EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
