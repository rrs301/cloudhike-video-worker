# CloudHike Video worker (LTX-2.5) for RunPod Serverless.
# Model weights are NOT in the image: they come from RunPod's model cache (Lightricks/LTX-2.5).
FROM runpod/pytorch:3.1.0-cu1320-torch280-ubuntu2404

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 UV_LINK_MODE=copy \
    TORCH_CUDA_ARCH_LIST="12.0" HF_HUB_ENABLE_HF_TRANSFER=1
RUN apt-get update && apt-get install -y --no-install-recommends git ffmpeg && rm -rf /var/lib/apt/lists/* \
    && (command -v uv || pip install --no-cache-dir uv)

# Official LTX-2 code, pinned to the commit we benchmarked.
ARG LTX_COMMIT=c3a7efb18256cba2d76cc32f5b47811d7c9ad642
WORKDIR /app
RUN git clone https://github.com/Lightricks/LTX-2.git && cd LTX-2 && git checkout ${LTX_COMMIT}
WORKDIR /app/LTX-2
RUN uv sync --extra natten
# NVFP4 kernels (Blackwell): smaller transformer = faster wake-up. If this build fails the
# worker falls back to bf16 automatically.
RUN uv sync --extra natten --group kernels || echo "WARN: ltx-kernels build failed, bf16 fallback"
RUN uv pip install --python .venv/bin/python runpod requests hf-transfer "huggingface_hub>=0.30"

COPY handler.py /app/handler.py
CMD ["/app/LTX-2/.venv/bin/python", "-u", "/app/handler.py"]
