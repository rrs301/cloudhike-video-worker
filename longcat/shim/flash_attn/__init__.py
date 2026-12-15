# Stand-in for flash-attn on Blackwell. Uses SageAttention (8-bit attention, ~2x faster than bf16 attention,
# near-lossless) when available and the shape fits; otherwise PyTorch SDPA.
import os, torch, torch.nn.functional as F
try:
    if os.environ.get("CH_SAGE", "1") != "1": raise ImportError
    from sageattention import sageattn as _sage
except Exception:
    _sage = None
_sage_failed = [False]

def _sdpa(q, k, v, softmax_scale, causal):
    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=softmax_scale, is_causal=causal)
    return o.transpose(1, 2)

def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **kw):
    # q, k, v: (B, S, H, D)
    if _sage is not None and not _sage_failed[0] and q.shape[-1] in (64, 96, 128) and q.dtype in (torch.float16, torch.bfloat16):
        try:
            return _sage(q, k, v, tensor_layout="NHD", is_causal=causal, sm_scale=softmax_scale)
        except Exception as e:
            _sage_failed[0] = True
            print("[shim] SageAttention failed, using SDPA:", repr(e)[:300], flush=True)
    return _sdpa(q, k, v, softmax_scale, causal)

def flash_attn_varlen_func(q,k,v,cu_seqlens_q,cu_seqlens_k,max_seqlen_q=None,max_seqlen_k=None,dropout_p=0.0,softmax_scale=None,causal=False,**kw):
    a=cu_seqlens_q.tolist(); b=cu_seqlens_k.tolist(); out=[]
    for i in range(len(a)-1):
        o = flash_attn_func(q[a[i]:a[i+1]][None], k[b[i]:b[i+1]][None], v[b[i]:b[i+1]][None], softmax_scale=softmax_scale, causal=causal)
        out.append(o[0])
    return torch.cat(out)
