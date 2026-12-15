# CloudHike Avatar worker (LongCat-Video-Avatar 1.6) for RunPod Serverless.
# Avatar weights come from RunPod's model cache (meituan-longcat/LongCat-Video-Avatar-1.6);
# the shared base parts (text encoder, VAE, tokenizer) are baked in here, text encoder converted to bf16.
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 HF_HUB_ENABLE_HF_TRANSFER=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg git curl && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "huggingface_hub[cli]" hf_transfer runpod requests \
 && pip freeze | grep -iE '^(torch|torchvision|torchaudio|triton)==' > /tmp/cons.txt \
 && pip install --no-cache-dir -c /tmp/cons.txt numpy==1.26.4 transformers==4.41.0 diffusers==0.35.1 loguru einops ftfy \
    psutil av opencv-python-headless==4.9.0.80 imageio imageio-ffmpeg scikit-learn scikit-image scipy soundfile soxr \
    librosa sympy sageattention==1.0.6 audio-separator==0.30.2 pyloudnorm onnxruntime-gpu==1.20.2 onnx setuptools ninja packaging
ARG LC_COMMIT=58eb336edc5c8c63389838727e40b8c18434e54e
RUN git clone https://github.com/meituan-longcat/LongCat-Video.git /app/code && cd /app/code && git checkout ${LC_COMMIT}
COPY longcat/shim /root/shim
COPY longcat/to_bf16.py /app/to_bf16.py
RUN for p in 'tokenizer/*' 'text_encoder/*' 'vae/*' 'scheduler/*'; do \
      hf download meituan-longcat/LongCat-Video --include "$p" --local-dir /app/weights/LongCat-Video || exit 1; done \
 && test -f /app/weights/LongCat-Video/tokenizer/tokenizer_config.json \
 && test -f /app/weights/LongCat-Video/text_encoder/config.json \
 && test -f /app/weights/LongCat-Video/vae/config.json \
 && python /app/to_bf16.py /app/weights/LongCat-Video/text_encoder && rm -rf /root/.cache/huggingface \
 && du -sh /app/weights/LongCat-Video/*
RUN python -c "import sys; sys.path[:0]=['/root/shim','/app/code']; import torch, transformers, diffusers, flash_attn, run_demo_avatar_single_audio_to_video; print('IMPORT_OK', torch.__version__)"
COPY longcat/handler.py /app/handler.py
CMD ["python", "-u", "/app/handler.py"]
