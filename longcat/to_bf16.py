# Convert a sharded fp32 safetensors folder to bf16 in place, one shard at a time (low RAM).
import sys, glob, json, os, torch
from safetensors.torch import load_file, save_file
d = sys.argv[1]
for f in sorted(glob.glob(f"{d}/*.safetensors")):
    sd = load_file(f); sd = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in sd.items()}
    save_file(sd, f + ".tmp", metadata={"format": "pt"}); os.replace(f + ".tmp", f); print("bf16", f, flush=True)
cfg = f"{d}/config.json"
if os.path.exists(cfg):
    c = json.load(open(cfg)); c["torch_dtype"] = "bfloat16"; json.dump(c, open(cfg, "w"), indent=2)
