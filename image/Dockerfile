# CloudHike Image worker (Z-Image Turbo) for RunPod Serverless. Weights come from RunPod's model cache.
FROM runpod/pytorch:3.1.0-cu1320-torch280-ubuntu2404
ENV PYTHONUNBUFFERED=1 UV_LINK_MODE=copy HF_HUB_ENABLE_HF_TRANSFER=1
# Clean venv with its own torch (CUDA 12.6 wheels: run on RTX 4090 / L4 / A5000 hosts with older drivers too).
RUN (command -v uv || pip install --break-system-packages uv) \
 && uv venv /opt/venv --python 3.12 \
 && uv pip install --python /opt/venv/bin/python torch==2.8.0 torchvision==0.23.0 \
        --index-url https://download.pytorch.org/whl/cu126 \
 && uv pip install --python /opt/venv/bin/python "diffusers==0.43.0" "transformers>=4.57" accelerate \
        safetensors sentencepiece runpod requests pillow hf-transfer "huggingface_hub>=0.30"
RUN /opt/venv/bin/python -c "import torch, diffusers, transformers; print('versions', torch.__version__, diffusers.__version__, transformers.__version__)" \
 && /opt/venv/bin/python -c "from diffusers import ZImagePipeline; print('ZImagePipeline OK')" 2>&1 | tail -5
COPY image/handler.py /app/handler.py
CMD ["/opt/venv/bin/python", "-u", "/app/handler.py"]
