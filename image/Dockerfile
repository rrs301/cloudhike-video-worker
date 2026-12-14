# CloudHike Image worker (Z-Image Turbo) for RunPod Serverless. Weights come from RunPod's model cache.
FROM runpod/pytorch:3.1.0-cu1320-torch280-ubuntu2404
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HUB_ENABLE_HF_TRANSFER=1
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/* \
    && pip install --break-system-packages "diffusers @ git+https://github.com/huggingface/diffusers" "transformers>=4.57" accelerate safetensors \
        sentencepiece runpod requests pillow hf-transfer "huggingface_hub>=0.30" \
    || pip install "diffusers @ git+https://github.com/huggingface/diffusers" "transformers>=4.57" accelerate safetensors sentencepiece runpod requests pillow hf-transfer "huggingface_hub>=0.30"
RUN python -c "from diffusers import ZImagePipeline; print('ZImagePipeline OK')"
COPY image/handler.py /app/handler.py
CMD ["python", "-u", "/app/handler.py"]
