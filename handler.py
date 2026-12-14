# CloudHike Video worker: LTX-2.5 distilled text/image-to-video on RunPod Serverless.
# Loads once per worker (weights stay on the GPU), then serves jobs until the worker sleeps.
import os, sys, time, glob, base64, tempfile, traceback, logging
T_START = time.time()
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
import torch, requests, runpod
from ltx_pipelines import DistilledPipeline
from ltx_pipelines.chunks import ChunkConfig
from ltx_pipelines.utils.media_io.encode import encode_video
from ltx_pipelines.utils.model_paths import ModelPaths
from ltx_pipelines.utils.types import ImageConditioningInput
from ltx_core.loader.registry import ModelRegistry
from ltx_core.loader.placement import RetentionPolicy, Placement

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = lambda *a: print("[cloudhike]", *a, flush=True)

REPO = "Lightricks/LTX-2.5"
QUANT = os.environ.get("CH_QUANT", "nvfp4")          # nvfp4 (fast load, Blackwell) | bf16
VAE = "vae/ltx-2.5-video-vae-conv-bf16.safetensors"   # lighter decoder: ~5 s faster per 10 s video
TRANSFORMER = {"nvfp4": "diffusion_models/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors",
               "bf16": "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors"}
FILES = ["text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors", VAE,
         "vae/ltx-2.5-audio-vae-bf16.safetensors",
         "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"]
MAX_SECONDS = float(os.environ.get("CH_MAX_SECONDS", "60"))


def model_dir(transformer_file):
    """RunPod cached model first; otherwise download only the files we need."""
    for snap in sorted(glob.glob(f"/runpod-volume/huggingface-cache/hub/models--Lightricks--LTX-2.5/snapshots/*/")):
        if all(os.path.exists(snap + f) for f in FILES + [transformer_file]):
            log("using RunPod cached model", snap); return snap.rstrip("/")
    from huggingface_hub import hf_hub_download
    dst = "/runpod-volume/ltx" if os.path.isdir("/runpod-volume") else "/tmp/ltx"
    log("cached model not found, downloading to", dst)
    for f in FILES + [transformer_file]:
        hf_hub_download(REPO, f, local_dir=dst, token=os.environ.get("HF_TOKEN"))
    return dst


def build(quant):
    tf = TRANSFORMER[quant]
    M = model_dir(tf)
    paths = ModelPaths.from_split(transformer_path=f"{M}/{tf}", text_encoder_path=f"{M}/{FILES[0]}",
                                  video_vae_path=f"{M}/{VAE}", audio_vae_path=f"{M}/{FILES[2]}")
    policy = None
    if quant == "nvfp4":
        from ltx_core.quantization.nvfp4 import build_nvfp4_prequant_policy, ActScale
        policy = build_nvfp4_prequant_policy(f"{M}/{tf}", act_scale=ActScale.STATIC)
    cuda = Placement(torch.device("cuda"))
    return DistilledPipeline(model_paths=paths, spatial_upsampler_path=f"{M}/{FILES[3]}", loras=[], quantization=policy,
                             registry=ModelRegistry(placement_policy=RetentionPolicy(clean=cuda, lora=cuda)))


def generate(prompt, seconds=10, height=704, width=1280, fps=24, seed=42, image=None, out=None, crf=23):
    nf = int(round(seconds * fps / 8)) * 8 + 1
    imgs = [ImageConditioningInput.at(image, 0, 1.0)] if image else []
    chunk = ChunkConfig(chunk_pixel_frames=241, next_video_carry_frames=25) if nf > 241 else None
    with torch.inference_mode():
        r = PIPE(prompt=prompt, seed=seed, height=height, width=width, frame_rate=fps, images=imgs,
                 num_frames=nf, chunk_config=chunk)
        encode_video(r.video, fps, r.audio, out, video_chunks_number=None, crf=crf)
    torch.cuda.synchronize()
    return nf


# ---- load at worker start (this is the "wake-up" cost) ----
def load_and_warm(quant):
    global PIPE
    PIPE = build(quant)
    t = time.time()
    # Tiny warm-up: weights land on the GPU and kernels are ready, so request #1 runs at full speed.
    generate("warm up", seconds=0.4, height=512, width=512, out="/tmp/warm.mp4")
    return time.time() - t

try:
    WARM_S = load_and_warm(QUANT)
except Exception:
    log("load failed with", QUANT, "-> falling back to bf16\n", traceback.format_exc()[-1500:])
    PIPE = None; torch.cuda.empty_cache()
    QUANT = "bf16"; WARM_S = load_and_warm(QUANT)
WAKE = {"boot_to_ready_s": round(time.time() - T_START, 1), "warmup_s": round(WARM_S, 1), "quant": QUANT}
log("ready", WAKE)
FIRST = True


def handler(job):
    global FIRST
    inp = job["input"]; t = time.time()
    if inp.get("warmup"):   # app pings this when the generator page opens: wakes the GPU, returns in ~1 s
        res = {"warm": True, "quant": QUANT}
        if FIRST:
            res["wake"] = WAKE; FIRST = False
        return res
    prompt = inp.get("prompt")
    if not prompt:
        return {"error": "prompt is required"}
    seconds = max(1.0, min(float(inp.get("seconds", 10)), MAX_SECONDS))
    work = tempfile.mkdtemp()
    image = None
    if inp.get("image_url"):
        image = os.path.join(work, "in.png")
        open(image, "wb").write(requests.get(inp["image_url"], timeout=60).content)
    out = os.path.join(work, "out.mp4")
    torch.cuda.reset_peak_memory_stats()
    nf = generate(prompt, seconds, int(inp.get("height", 704)), int(inp.get("width", 1280)),
                  float(inp.get("fps", 24)), int(inp.get("seed", 42)), image, out, int(inp.get("crf", 23)))
    res = {"seconds": seconds, "frames": nf, "gen_s": round(time.time() - t, 1),
           "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1), "quant": QUANT}
    if FIRST:
        res["wake"] = WAKE; FIRST = False
    if inp.get("upload_url"):   # presigned PUT URL (S3/R2/etc.) -> no big payloads
        with open(out, "rb") as f:
            requests.put(inp["upload_url"], data=f, headers={"Content-Type": "video/mp4"}, timeout=300).raise_for_status()
        res["uploaded"] = True
    else:
        size = os.path.getsize(out); res["mb"] = round(size / 2**20, 1)
        if size > 14 * 2**20:   # RunPod caps responses at 20 MB (base64 adds ~33%)
            res["error"] = f"video is {res['mb']} MB; pass upload_url (presigned PUT) for long videos"
        else:
            res["video_base64"] = base64.b64encode(open(out, "rb").read()).decode()
    return res


runpod.serverless.start({"handler": handler})
