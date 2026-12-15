from flash_attn import flash_attn_varlen_func as _v, flash_attn_func as _f
def flash_attn_func(*a,**k): return (_f(*a,**k),None)
def flash_attn_varlen_func(*a,**k): return (_v(*a,**k),None)
