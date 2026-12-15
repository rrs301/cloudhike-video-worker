# SDPA stand-in for flash-attn (works on Blackwell without building flash-attn).
import torch, torch.nn.functional as F
def flash_attn_func(q,k,v,dropout_p=0.0,softmax_scale=None,causal=False,**kw):
    o=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),scale=softmax_scale,is_causal=causal)
    return o.transpose(1,2)
def flash_attn_varlen_func(q,k,v,cu_seqlens_q,cu_seqlens_k,max_seqlen_q=None,max_seqlen_k=None,dropout_p=0.0,softmax_scale=None,causal=False,**kw):
    a=cu_seqlens_q.tolist(); b=cu_seqlens_k.tolist(); out=[]
    for i in range(len(a)-1):
        t=lambda x,s,e:x[s:e].transpose(0,1)[None]
        o=F.scaled_dot_product_attention(t(q,a[i],a[i+1]),t(k,b[i],b[i+1]),t(v,b[i],b[i+1]),scale=softmax_scale,is_causal=causal)
        out.append(o[0].transpose(0,1))
    return torch.cat(out)
