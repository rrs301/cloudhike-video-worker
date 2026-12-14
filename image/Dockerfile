# CloudHike Image worker (Z-Image Turbo) for RunPod Serverless. Weights come from RunPod's model cache.
FROM runpod/pytorch:3.1.0-cu1320-torch280-ubuntu2404
ENV PYTHONUNBUFFERED=1 UV_LINK_MODE=copy HF_HUB_ENABLE_HF_TRANSFER=1
# venv that reuses the image's CUDA torch, plus our packages (avoids the system-pip lock).
RUN (command -v uv || pip install --break-system-packages uv) \
 && uv venv /opt/venv --system-site-packages \
 && uv pip install --python /opt/venv/bin/python "diffusers==0.43.0" "transformers>=4.57" accelerate \
        safetensors sentencepiece runpod requests pillow hf-transfer "huggingface_hub>=0.30"
RUN /opt/venv/bin/python -c "import torch; from diffusers import ZImagePipeline; print('OK', torch.__version__)"
COPY image/handler.py /app/handler.py
CMD ["/opt/venv/bin/python", "-u", "/app/handler.py"]
