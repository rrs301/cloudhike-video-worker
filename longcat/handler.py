# CloudHike Avatar worker: LongCat-Video-Avatar 1.6 (MIT) photo + voice -> talking video, RunPod Serverless.
# The model is loaded once per worker and kept on the GPU; each request runs only the per-job part.
import os, sys, io, json, math, time, glob, base64, inspect, textwrap, tempfile, subprocess, traceback
T0 = time.time()
os.environ.update({"RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": "0", "MASTER_ADDR": "127.0.0.1",
                   "MASTER_PORT": os.environ.get("MASTER_PORT", "29511")})
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
CODE = "/app/code"
sys.path.insert(0, "/root/shim"); sys.path.insert(0, CODE); os.chdir(CODE)
import requests, runpod, librosa, numpy as np, torch
from PIL import Image

log = lambda *a: print("[cloudhike-avatar]", *a, flush=True)

# ---- weights: RunPod model cache (avatar repo) + base parts baked into the image ----
snaps = sorted(glob.glob("/runpod-volume/huggingface-cache/hub/models--meituan-longcat--LongCat-Video-Avatar-1.6/snapshots/*/"))
AV = snaps[-1].rstrip("/") if snaps else None
if AV is None:   # no cache (e.g. local test): download only what we use
    from huggingface_hub import snapshot_download
    AV = snapshot_download("meituan-longcat/LongCat-Video-Avatar-1.6", local_dir="/tmp/lcav",
                           allow_patterns=["base_model/*", "loraA/*", "loraB/*", "whisper-large-v3/*", "vocal_separator/*",
                                           "scheduler/*", "config.json", "model_index.json"])
os.makedirs(f"{CODE}/weights", exist_ok=True)
# The demo reads "<avatar dir>/../LongCat-Video", so the avatar dir must be a real folder next to it
# (a symlink to the cache snapshot would make ".." point into the cache). Link its contents instead.
if not os.path.islink(f"{CODE}/weights/LongCat-Video"):
    os.symlink("/app/weights/LongCat-Video", f"{CODE}/weights/LongCat-Video")
avd = f"{CODE}/weights/LongCat-Video-Avatar-1.6"
os.makedirs(avd, exist_ok=True)
for item in os.listdir(AV):
    if not os.path.lexists(f"{avd}/{item}"): os.symlink(f"{AV}/{item}", f"{avd}/{item}")
log("weights", AV)

import run_demo_avatar_single_audio_to_video as demo

# ---- config (load-time) ----
MIX = os.environ.get("CH_MIX", "0") == "1"          # 1 = official LoRA mix (DMD first steps, OPSD rest); 0 = merged OPSD LoRA (+KV cache, faster)
COMPILE = os.environ.get("CH_COMPILE", "0") == "1"  # torch.compile DiT+VAE (faster per step, ~2 min compile on a fresh worker)
INT8 = os.environ.get("CH_INT8", "0") == "1"
RES = os.environ.get("CH_RES", "480p")
BASE = ["--context_parallel_size", "1", "--checkpoint_dir=./weights/LongCat-Video-Avatar-1.6", "--stage_1=ai2v",
        "--model_type", "avatar-v1.6", "--use_distill", "--lora_path", "loraB/lora.safetensors", "--resolution", RES,
        "--ref_img_index", "10", "--mask_frame_range", "0"]
BASE += ["--mix_steps", "4", "--mix_alpha", "1.0"] if MIX else ["--mix_steps", "0", "--lora_multiplier", "1.0"]
if COMPILE: BASE += ["--compile_dit", "--compile_vae"]
if INT8: BASE += ["--use_int8"]

SRC = inspect.getsource(demo.generate)
CUT = "    os.makedirs(output_dir, exist_ok=True)\n"
head, tail = SRC.split(CUT, 1)
SETUP = textwrap.dedent(head.split("\n", 1)[1])
JOB = textwrap.dedent(CUT + tail).replace("global_seed = 42", "global_seed = JOB_SEED")


def make_args(extra):
    sys.argv = ["x"] + BASE + extra
    return demo._parse_args()


def fast_vocals(vs, path, sample_rate=16000, batch_size=2, duration=None):
    # Clean voiceovers (TTS / studio mic) don't need vocal separation: load + normalize only.
    y, _ = librosa.load(path, sr=sample_rate, mono=True, duration=duration)
    p = float(np.abs(y).max()) or 1.0
    return (y / p * 0.9).astype(np.float32), sample_rate


# stub inputs so the setup part can read its json
STUB = f"{CODE}/stub.json"
Image.new("RGB", (480, 832), "gray").save(f"{CODE}/stub.png")
subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "2", f"{CODE}/stub.wav"])
json.dump({"prompt": "x", "cond_image": "stub.png", "cond_audio": {"person1": "stub.wav"}}, open(STUB, "w"))
G = dict(demo.__dict__)
G["args"] = make_args(["--input_json", STUB, "--num_segments", "1", "--output_dir", "/tmp/out_stub"])
t = time.time()
LOAD_ERROR = None
try:
    exec(compile(SETUP, "setup", "exec"), G)
except Exception:   # don't crash-loop (each restart bills a model load); report the error on every job instead
    LOAD_ERROR = traceback.format_exc()[-2000:]; log("LOAD FAILED", LOAD_ERROR)
WAKE = {"boot_to_ready_s": round(time.time() - T0, 1), "model_load_s": round(time.time() - t, 1),
        "config": {"mix": MIX, "compile": COMPILE, "int8": INT8, "res": RES, "sage": os.environ.get("CH_SAGE", "1")}, "gpu": torch.cuda.get_device_name(0), "load_error": bool(LOAD_ERROR)}
log("ready", WAKE)
FIRST = True

DEFAULT_PROMPT = ("A person talking naturally to the camera with clear lip movements, subtle head motion and "
                  "natural facial expressions, realistic, stable identity, good lighting")
ASPECTS = {"9:16": 9 / 16, "16:9": 16 / 9, "1:1": 1.0, "3:4": 3 / 4, "4:3": 4 / 3}


def segments_for(sec):
    # first segment = 93 frames, each continuation adds 80 frames, at 25 fps
    return 1 + max(0, math.ceil((sec - 93 / 25) / (80 / 25) - 1e-6))


def prep_image(path, aspect):
    im = Image.open(path).convert("RGB")
    if aspect in ASPECTS:   # center crop to the requested shape (keeps the face if it is centered)
        r = ASPECTS[aspect]; w, h = im.size
        if w / h > r: nw = int(h * r); im = im.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
        else: nh = int(w / r); im = im.crop((0, max(0, (h - nh) // 3), w, max(0, (h - nh) // 3) + nh))
    im.save(path)
    return im.size


def handler(job):
    global FIRST
    inp = job["input"]; t0 = time.time()
    base = {"gpu": WAKE["gpu"], "config": WAKE["config"]}
    if FIRST:
        base["wake"] = WAKE; FIRST = False
    if LOAD_ERROR:
        return {"error": "model failed to load: " + LOAD_ERROR, **base}
    if inp.get("warmup"):
        return {"warm": True, **base}
    if not inp.get("image_url") or not (inp.get("audio_url") or inp.get("speech_url") or inp.get("audio_base64")):
        return {"error": "image_url and audio_url (or audio_base64) are required", **base}
    work = tempfile.mkdtemp(dir="/tmp")
    try:
        img, aud = f"{work}/in.png", f"{work}/in_audio"
        r = requests.get(inp["image_url"], timeout=120); r.raise_for_status(); open(img, "wb").write(r.content)
        if inp.get("audio_base64"):   # small clips can be sent inline (RunPod request limit ~10 MB)
            open(aud, "wb").write(base64.b64decode(inp["audio_base64"].split(",")[-1]))
        else:
            r = requests.get(inp.get("audio_url") or inp.get("speech_url"), timeout=120); r.raise_for_status(); open(aud, "wb").write(r.content)
        if inp.get("max_seconds"):   # e.g. only the first 10 s of a longer voiceover
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", aud, "-t", str(float(inp["max_seconds"])), f"{aud}.wav"], check=True)
            os.replace(f"{aud}.wav", aud)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", aud, "-ac", "1", "-ar", "16000", f"{work}/in.wav"], check=True)
        aud = f"{work}/in.wav"
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", aud],
                                   capture_output=True, text=True).stdout.strip())
        max_s = float(os.environ.get("CH_MAX_SECONDS", "60"))
        if dur > max_s:
            return {"error": f"audio is {dur:.1f}s; max {max_s:.0f}s", **base}
        size = prep_image(img, inp.get("aspect_ratio", "original"))
        segs = segments_for(dur)
        steps = max(2, min(int(inp.get("steps", 8)), 16))
        out_dir = f"{work}/out"
        jf = f"{work}/job.json"
        json.dump({"prompt": inp.get("prompt") or DEFAULT_PROMPT, "cond_image": img, "cond_audio": {"person1": aud}}, open(jf, "w"))
        g = G
        g["args"] = make_args(["--input_json", jf, "--num_segments", str(segs), "--output_dir", out_dir])
        g["input_data"] = json.load(open(jf)); g["prompt"] = g["input_data"]["prompt"]
        g.update(raw_speech_path=aud, num_segments=segs, output_dir=out_dir, num_inference_steps=steps,
                 JOB_SEED=int(inp.get("seed", 42)), separate_vocals=fast_vocals)
        torch.cuda.reset_peak_memory_stats()
        tg = time.time()
        exec(compile(JOB, "job", "exec"), g)
        gen_s = time.time() - tg
        mp4s = sorted(glob.glob(f"{out_dir}/*.mp4"), key=os.path.getmtime)
        if not mp4s:
            return {"error": "no video produced", **base}
        final = f"{work}/final.mp4"   # trim the padded tail to the audio length, web-friendly mp4
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", mp4s[-1], "-t", f"{dur:.3f}", "-c:v", "libx264",
                        "-crf", str(int(inp.get("crf", 20))), "-preset", "veryfast", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", final], check=True)
        res = {"seconds": round(dur, 2), "segments": segs, "steps": steps, "image_size": size,
               "gen_s": round(gen_s, 1), "total_s": round(time.time() - t0, 1),
               "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1), **base}
        if inp.get("upload_url"):
            with open(final, "rb") as f:
                requests.put(inp["upload_url"], data=f, headers={"Content-Type": "video/mp4"}, timeout=300).raise_for_status()
            res["uploaded"] = True
        else:
            data = open(final, "rb").read(); res["mb"] = round(len(data) / 2**20, 1)
            if len(data) > 14 * 2**20:
                res["error"] = f"video is {res['mb']} MB; pass upload_url for long videos"
            else:
                res["video_base64"] = base64.b64encode(data).decode()
        return res
    except Exception:
        return {"error": traceback.format_exc()[-1500:], **base}
    finally:
        subprocess.run(["rm", "-rf", work])


runpod.serverless.start({"handler": handler})
