# ---------------------------------------------------------------------------
# Twinner01 Inference API — Docker image
# ---------------------------------------------------------------------------
FROM pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential && \
    rm -rf /var/lib/apt/lists/*

# Python deps
COPY api/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files needed at runtime
COPY models/              /app/models/
COPY examples/twinner01/twinner01_classes_config.py /app/examples/twinner01/twinner01_classes_config.py
COPY api/app.py           /app/app.py

# Copy the trained checkpoint (adjust the source path as needed)
# The default env var below must match wherever you place the checkpoint.
ARG CHECKPOINT_SRC=log/twinner01_sem_seg/default/checkpoints/best_model.pth
COPY ${CHECKPOINT_SRC} /app/checkpoint/best_model.pth

# Runtime configuration
ENV MODEL_NAME=pointnet2_sem_seg
ENV CHECKPOINT_PATH=/app/checkpoint/best_model.pth
ENV GPU_ID=0

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
