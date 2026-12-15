# CloudHike Image worker: Z-Image Turbo (Apache-2.0) text-to-image on RunPod Serverless.
import os, io, time, glob, base64, traceback
T_START = time.time()
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch, requests, runpod
from diffusers import ZImagePipeline, ZImageImg2ImgPipeline
from PIL import Image

log = lambda *a: print("[cloudhike-image]", *a, flush=True)
REPO = "Tongyi-MAI/Z-Image-Turbo"
MAX_IMAGES = int(os.environ.get("CH_MAX_IMAGES", "4"))
SIZES = {"1:1": (1024, 1024), "16:9": (1344, 768), "9:16": (768, 1344), "4:3": (1152, 864),
         "3:4": (864, 1152), "3:2": (1216, 832), "2:3": (832, 1216)}


def model_path():
    snaps = sorted(glob.glob("/runpod-volume/huggingface-cache/hub/models--Tongyi-MAI--Z-Image-Turbo/snapshots/*/"))
    if snaps:
        log("using RunPod cached model", snaps[-1]); return snaps[-1]
    log("cached model not found, downloading"); return REPO


GPU = torch.cuda.get_device_name(0)
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / 2**30
PIPE = ZImagePipeline.from_pretrained(model_path(), torch_dtype=torch.bfloat16, low_cpu_mem_usage=False)
OFFLOAD = False
try:
    if VRAM_GB < 23:
        raise torch.cuda.OutOfMemoryError("small GPU")
    PIPE.to("cuda")
except torch.cuda.OutOfMemoryError:
    log("not enough VRAM for full GPU placement -> CPU offload"); torch.cuda.empty_cache()
    PIPE.enable_model_cpu_offload(); OFFLOAD = True


if VRAM_GB < 30:   # 24 GB cards: decode in tiles so the VAE step doesn't run out of memory
    try:
        PIPE.vae.enable_tiling(); PIPE.vae.enable_slicing(); log("VAE tiling on")
    except Exception as e:
        log("VAE tiling unavailable", e)


I2I = None   # image-to-image pipeline, shares the same loaded weights (no extra GPU memory)


def gen(prompt, w, h, steps, seed, n, init=None, strength=0.6):
    # One image at a time (seed, seed+1, ...): constant memory, fits 24 GB GPUs at any batch size.
    global I2I
    if init is not None and I2I is None:
        I2I = ZImageImg2ImgPipeline(**PIPE.components)
    out = []
    with torch.inference_mode():
        for i in range(n):
            g = torch.Generator("cuda").manual_seed(seed + i)
            if init is None:
                out += PIPE(prompt=prompt, height=h, width=w, num_inference_steps=steps, guidance_scale=0.0,
                            generator=g).images
            else:
                out += I2I(prompt=prompt, image=init, strength=strength, height=h, width=w,
                           num_inference_steps=steps, guidance_scale=0.0, generator=g).images
            if n > 1:
                torch.cuda.empty_cache()
    return out


T_LOADED = time.time()
try:
    gen("warm up", 512, 512, 2, 0, 1)        # kernels ready before the first real request
except torch.cuda.OutOfMemoryError:
    if not OFFLOAD:
        log("OOM during warm-up -> CPU offload"); PIPE.to("cpu"); torch.cuda.empty_cache()
        PIPE.enable_model_cpu_offload(); OFFLOAD = True; gen("warm up", 512, 512, 2, 0, 1)
WAKE = {"boot_to_ready_s": round(time.time() - T_START, 1), "warmup_s": round(time.time() - T_LOADED, 1),
        "gpu": GPU, "vram_gb": round(VRAM_GB), "cpu_offload": OFFLOAD}
log("ready", WAKE)
FIRST = True


def handler(job):
    global FIRST
    inp = job["input"]; t = time.time()
    base = {"gpu": GPU}
    if FIRST:
        base["wake"] = WAKE; FIRST = False
    if inp.get("warmup"):
        return {"warm": True, **base}
    prompt = (inp.get("prompt") or "").strip()
    if not prompt:
        return {"error": "prompt is required", **base}
    if len(prompt) > 2000:
        return {"error": "prompt too long (max 2000 chars)", **base}
    init = None
    if inp.get("image_url"):   # image-to-image: restyle / vary an input image
        try:
            r = requests.get(inp["image_url"], timeout=60); r.raise_for_status()
            init = Image.open(io.BytesIO(r.content)).convert("RGB")
        except Exception as e:
            return {"error": f"could not load image_url: {e}", **base}
    strength = max(0.05, min(float(inp.get("strength", 0.6)), 1.0))
    if init is not None and not inp.get("aspect_ratio") and not inp.get("width"):
        sc = (1024 * 1024 / (init.width * init.height)) ** 0.5   # keep the input's shape, ~1 MP
        default_wh = (int(init.width * sc), int(init.height * sc))
    else:
        default_wh = (int(inp.get("width", 1024)), int(inp.get("height", 1024)))
    w, h = SIZES.get(inp.get("aspect_ratio", ""), default_wh)
    w, h = max(256, min(2048, w // 16 * 16)), max(256, min(2048, h // 16 * 16))
    if init is not None:
        init = init.resize((w, h), Image.LANCZOS)
    n = max(1, min(int(inp.get("num_images", 1)), MAX_IMAGES))
    steps = max(4, min(int(inp.get("steps", 9)), 20))
    seed = int(inp.get("seed", int(time.time()) % 2**31))
    fmt = inp.get("format", "webp").lower()
    fmt = fmt if fmt in ("webp", "jpeg", "png") else "webp"
    torch.cuda.reset_peak_memory_stats()
    try:
        imgs = gen(prompt, w, h, steps, seed, n, init, strength)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"error": f"out of GPU memory at {w}x{h}; try a smaller size", **base}
    gen_s = time.time() - t
    uploads = inp.get("upload_urls") or []
    out = []
    for i, im in enumerate(imgs):
        buf = io.BytesIO(); im.save(buf, format=fmt.upper(), **({} if fmt == "png" else {"quality": 92}))
        data = buf.getvalue()
        if i < len(uploads):   # presigned PUT URLs -> straight into CloudHike storage
            requests.put(uploads[i], data=data, headers={"Content-Type": f"image/{fmt}"}, timeout=120).raise_for_status()
            out.append({"uploaded": True})
        else:
            out.append({"image_base64": base64.b64encode(data).decode(), "format": fmt})
    return {"images": out, "width": w, "height": h, "seed": seed, "steps": steps, "num_images": n, "mode": "image-to-image" if init is not None else "text-to-image",
            "gen_s": round(gen_s, 2), "per_image_s": round(gen_s / n, 2), "total_s": round(time.time() - t, 2),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1), "cpu_offload": OFFLOAD, **base}


runpod.serverless.start({"handler": handler})
