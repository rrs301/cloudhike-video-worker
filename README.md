# CloudHike Video worker

Text-to-video and image-to-video (with audio) on RunPod Serverless, $0 when idle.
Built on LTX-2.5 by Lightricks (LTX-2 Community License; see the upstream license for use restrictions,
which must be passed on to users).

## Request

```json
{"input": {"prompt": "A cinematic shot of ...", "seconds": 10, "width": 1280, "height": 704,
           "image_url": "optional start image", "seed": 42, "upload_url": "optional presigned PUT URL"}}
```

Videos longer than 10 s are made in 10 s windows that carry the last second over, so motion and audio stay continuous.
Pre-warm: send `{"input": {"warmup": true}}` when the user opens the generator page. The worker wakes and loads
the model while they type, and returns `{"warm": true}` in ~1 s once loaded.

Without `upload_url`, the video comes back as `video_base64`.

## Endpoint settings

- GPU: RTX PRO 6000 (Blackwell, 96 GB)
- Cached model: `Lightricks/LTX-2.5` (needs `HF_TOKEN` env = `{{ RUNPOD_SECRET_HF_TOKEN }}`)
- Active workers 0, idle timeout ~120 s, FlashBoot on
- Env `CH_QUANT=nvfp4` (default) or `bf16`
