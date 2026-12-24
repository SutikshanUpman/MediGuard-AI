FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    HF_HOME=/tmp/huggingface \
    MPLCONFIGDIR=/tmp/matplotlib

# Non-root UID 1000 required by Hugging Face Docker Spaces.
RUN useradd -m -u 1000 user \
    && mkdir -p /tmp/huggingface /tmp/matplotlib /app \
    && chown -R user:user /tmp/huggingface /tmp/matplotlib /app

# Install CPU-only PyTorch first so Hugging Face CPU Basic builds stay fast
# and never download a multi-GB CUDA wheel.
COPY --chown=user:user requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user mediguard ./mediguard
COPY --chown=user:user agents ./agents
COPY --chown=user:user train ./train
COPY --chown=user:user server ./server
COPY --chown=user:user eval.py openenv.yaml README.md entrypoint.sh ./
RUN chmod +x entrypoint.sh

USER user

EXPOSE 7860

CMD ["./entrypoint.sh"]
