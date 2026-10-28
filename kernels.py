"""Fused Triton kernels for the engine.

  add_rmsnorm      residual add + RMSNorm in one pass (one read, two writes)
  rope_cache       RoPE on q and k, and the write of k and v into the paged KV cache, in one kernel
  swiglu           silu(gate) * up from the fused gate/up matmul output
  flash_prefill    FlashAttention-2 style causal attention, grouped-query, online softmax
  paged_decode     PagedAttention v2 / flash-decoding: block-table gather, online softmax, split over the context,
                   all query heads of one KV head handled together (GQA), then a small reduction kernel

All of them avoid host syncs, so a whole decode step can be captured in a CUDA graph.
"""
import torch
import triton
import triton.language as tl


# ============================================================================ add + RMSNorm
@triton.jit
def _add_rmsnorm(x_ptr, r_ptr, w_ptr, o_ptr, ro_ptr, N, eps, HAS_RES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    m = cols < N
    s = tl.load(x_ptr + row * N + cols, mask=m, other=0.0).to(tl.float32)
    if HAS_RES:
        s = s + tl.load(r_ptr + row * N + cols, mask=m, other=0.0).to(tl.float32)
        s = s.to(ro_ptr.dtype.element_ty).to(tl.float32)             # the residual stream lives in the model dtype
        tl.store(ro_ptr + row * N + cols, s.to(ro_ptr.dtype.element_ty), mask=m)
    rstd = tl.rsqrt(tl.sum(s * s, axis=0) / N + eps)
    w = tl.load(w_ptr + cols, mask=m, other=0.0)
    y = (s * rstd).to(o_ptr.dtype.element_ty) * w
    tl.store(o_ptr + row * N + cols, y, mask=m)


def add_rmsnorm(x, residual, weight, eps):
    """Returns (new_residual, normed). With residual=None it is a plain RMSNorm and new_residual is x."""
    T, N = x.shape
    out = torch.empty_like(x)
    res_out = torch.empty_like(x) if residual is not None else x
    _add_rmsnorm[(T,)](x, residual if residual is not None else x, weight, out, res_out, N, eps,
                       HAS_RES=residual is not None, BLOCK=triton.next_power_of_2(N))
    return res_out, out


# ============================================================================ RoPE + KV-cache write
@triton.jit
def _rope_cache(qkv_ptr, cos_ptr, sin_ptr, pos_ptr, slot_ptr, q_ptr, k_ptr, v_ptr, kc_ptr, vc_ptr,
                NH: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr):
    t = tl.program_id(0)
    h = tl.program_id(1)                                   # 0..NH-1 are q heads, then NKV k heads (v rides along)
    HALF: tl.constexpr = HD // 2
    d = tl.arange(0, HALF)
    pos = tl.load(pos_ptr + t)
    c = tl.load(cos_ptr + pos * HD + d).to(tl.float32)
    s = tl.load(sin_ptr + pos * HD + d).to(tl.float32)
    row = (NH + 2 * NKV) * HD
    if h < NH:
        base = qkv_ptr + t * row + h * HD
        x1 = tl.load(base + d).to(tl.float32)
        x2 = tl.load(base + HALF + d).to(tl.float32)
        o = q_ptr + t * NH * HD + h * HD
        tl.store(o + d, (x1 * c - x2 * s).to(q_ptr.dtype.element_ty))
        tl.store(o + HALF + d, (x2 * c + x1 * s).to(q_ptr.dtype.element_ty))
    else:
        kh = h - NH
        slot = tl.load(slot_ptr + t)
        base = qkv_ptr + t * row + NH * HD + kh * HD
        x1 = tl.load(base + d).to(tl.float32)
        x2 = tl.load(base + HALF + d).to(tl.float32)
        k1 = (x1 * c - x2 * s).to(k_ptr.dtype.element_ty)
        k2 = (x2 * c + x1 * s).to(k_ptr.dtype.element_ty)
        ko = k_ptr + t * NKV * HD + kh * HD
        tl.store(ko + d, k1)
        tl.store(ko + HALF + d, k2)
        kc = kc_ptr + (slot * NKV + kh) * HD
        tl.store(kc + d, k1)
        tl.store(kc + HALF + d, k2)
        vb = qkv_ptr + t * row + (NH + NKV) * HD + kh * HD
        v1 = tl.load(vb + d)
        v2 = tl.load(vb + HALF + d)
        vo = v_ptr + t * NKV * HD + kh * HD
        tl.store(vo + d, v1)
        tl.store(vo + HALF + d, v2)
        vc = vc_ptr + (slot * NKV + kh) * HD
        tl.store(vc + d, v1)
        tl.store(vc + HALF + d, v2)


def rope_cache(qkv, cos, sin, pos, slots, k_cache, v_cache, nh, nkv, hd):
    """qkv: [T, (nh+2nkv)*hd]. Writes rotated k and v into the flat cache views and returns (q, k, v) for this step."""
    T = qkv.shape[0]
    q = torch.empty(T, nh, hd, device=qkv.device, dtype=qkv.dtype)
    k = torch.empty(T, nkv, hd, device=qkv.device, dtype=qkv.dtype)
    v = torch.empty_like(k)
    _rope_cache[(T, nh + nkv)](qkv, cos, sin, pos, slots, q, k, v, k_cache, v_cache, NH=nh, NKV=nkv, HD=hd)
    return q, k, v


# ============================================================================ SwiGLU
@triton.jit
def _swiglu(gu_ptr, o_ptr, I, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = cols < I
    g = tl.load(gu_ptr + row * 2 * I + cols, mask=m, other=0.0).to(tl.float32)
    u = tl.load(gu_ptr + row * 2 * I + I + cols, mask=m, other=0.0).to(tl.float32)
    tl.store(o_ptr + row * I + cols, (g * tl.sigmoid(g) * u).to(o_ptr.dtype.element_ty), mask=m)


def swiglu(gu):
    T, I2 = gu.shape
    I = I2 // 2
    out = torch.empty(T, I, device=gu.device, dtype=gu.dtype)
    _swiglu[(T, triton.cdiv(I, 1024))](gu, out, I, BLOCK=1024)
    return out


# ============================================================================ FlashAttention-2 forward (prefill)
@triton.jit
def _flash_fwd(q_ptr, k_ptr, v_ptr, o_ptr, L, scale,
               NH: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    h = tl.program_id(1)
    kvh = h // (NH // NKV)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, HD)
    q = tl.load(q_ptr + (offs_m[:, None] * NH + h) * HD + offs_d[None, :], mask=offs_m[:, None] < L, other=0.0)
    m_i = tl.full([BM], float("-inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, HD], tl.float32)
    hi = tl.minimum((pid_m + 1) * BM, L)                    # causal: nothing to the right of the diagonal block
    for start in range(0, hi, BN):
        offs_n = start + tl.arange(0, BN)
        kv_mask = offs_n[:, None] < L
        k = tl.load(k_ptr + (offs_n[:, None] * NKV + kvh) * HD + offs_d[None, :], mask=kv_mask, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        keep = (offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] < L)
        s = tl.where(keep, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(v_ptr + (offs_n[:, None] * NKV + kvh) * HD + offs_d[None, :], mask=kv_mask, other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(o_ptr + (offs_m[:, None] * NH + h) * HD + offs_d[None, :], out.to(o_ptr.dtype.element_ty), mask=offs_m[:, None] < L)


def flash_prefill(q, k, v):
    """q: [L, nh, hd], k/v: [L, nkv, hd] -> [L, nh*hd]"""
    L, nh, hd = q.shape
    nkv = k.shape[1]
    out = torch.empty(L, nh * hd, device=q.device, dtype=q.dtype)
    BM = BN = 64
    _flash_fwd[(triton.cdiv(L, BM), nh)](q, k, v, out, L, hd ** -0.5, NH=nh, NKV=nkv, HD=hd, BM=BM, BN=BN, num_warps=4, num_stages=2)
    return out


# ============================================================================ PagedAttention v2 (decode)
@triton.jit
def _paged_stage1(q_ptr, kc_ptr, vc_ptr, bt_ptr, len_ptr, m_ptr, l_ptr, o_ptr, scale, stride_bt, bps,
                  NKV: tl.constexpr, REP: tl.constexpr, HD: tl.constexpr, BS: tl.constexpr, NSPLIT: tl.constexpr, BH: tl.constexpr):
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    sp = tl.program_id(2)
    hq = kvh * REP + tl.arange(0, BH)                          # the REP query heads that share this KV head
    d = tl.arange(0, HD)
    NH: tl.constexpr = NKV * REP
    q = tl.load(q_ptr + (b * NH + hq[:, None]) * HD + d[None, :], mask=(tl.arange(0, BH)[:, None] < REP), other=0.0)
    seq_len = tl.load(len_ptr + b)
    nblocks = (seq_len + BS - 1) // BS
    start = sp * bps
    end = tl.minimum(start + bps, nblocks)
    m_i = tl.full([BH], float("-inf"), tl.float32)
    l_i = tl.zeros([BH], tl.float32)
    acc = tl.zeros([BH, HD], tl.float32)
    offs = tl.arange(0, BS)
    for blk in range(start, end):
        phys = tl.load(bt_ptr + b * stride_bt + blk)
        base = (phys * BS + offs[:, None]) * NKV * HD + kvh * HD + d[None, :]
        k = tl.load(kc_ptr + base)
        s = tl.dot(q, tl.trans(k)) * scale                    # [BH, BS]
        s = tl.where((blk * BS + offs)[None, :] < seq_len, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(vc_ptr + base)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    idx = ((b * NKV + kvh) * NSPLIT + sp) * BH
    r = tl.arange(0, BH)
    tl.store(m_ptr + idx + r, m_i)
    tl.store(l_ptr + idx + r, l_i)
    tl.store(o_ptr + (idx + r[:, None]) * HD + d[None, :], acc)


@triton.jit
def _paged_stage2(m_ptr, l_ptr, o_ptr, out_ptr, NKV: tl.constexpr, REP: tl.constexpr, HD: tl.constexpr,
                  NSPLIT: tl.constexpr, BH: tl.constexpr):
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    r = tl.arange(0, BH)
    d = tl.arange(0, HD)
    NH: tl.constexpr = NKV * REP
    base = (b * NKV + kvh) * NSPLIT
    m_max = tl.full([BH], float("-inf"), tl.float32)
    for s in tl.static_range(NSPLIT):
        m_max = tl.maximum(m_max, tl.load(m_ptr + (base + s) * BH + r))
    l_tot = tl.zeros([BH], tl.float32)
    acc = tl.zeros([BH, HD], tl.float32)
    for s in tl.static_range(NSPLIT):
        w = tl.exp(tl.load(m_ptr + (base + s) * BH + r) - m_max)
        l_tot += w * tl.load(l_ptr + (base + s) * BH + r)
        acc += w[:, None] * tl.load(o_ptr + ((base + s) * BH + r[:, None]) * HD + d[None, :])
    out = acc / l_tot[:, None]
    hq = kvh * REP + r
    tl.store(out_ptr + (b * NH + hq[:, None]) * HD + d[None, :], out.to(out_ptr.dtype.element_ty), mask=r[:, None] < REP)


def paged_decode(q, k_cache, v_cache, block_tables, lens, block_size, max_blocks, n_split=None):
    """q: [B, nh, hd]; caches: [num_blocks, block_size, nkv, hd] (one layer); block_tables: [B, >=max_blocks]; lens: [B]."""
    B, nh, hd = q.shape
    nkv = k_cache.shape[2]
    rep = nh // nkv
    BH = max(16, triton.next_power_of_2(rep))
    n_split = n_split or max(1, min(16, triton.cdiv(max_blocks, 8)))
    bps = triton.cdiv(max_blocks, n_split)
    dev = q.device
    m = torch.empty(B, nkv, n_split, BH, device=dev, dtype=torch.float32)
    l = torch.empty_like(m)
    o = torch.empty(B, nkv, n_split, BH, hd, device=dev, dtype=torch.float32)
    out = torch.empty(B, nh, hd, device=dev, dtype=q.dtype)
    _paged_stage1[(B, nkv, n_split)](q, k_cache, v_cache, block_tables, lens, m, l, o, hd ** -0.5, block_tables.stride(0), bps,
                                     NKV=nkv, REP=rep, HD=hd, BS=block_size, NSPLIT=n_split, BH=BH, num_warps=4)
    _paged_stage2[(B, nkv)](m, l, o, out, NKV=nkv, REP=rep, HD=hd, NSPLIT=n_split, BH=BH, num_warps=4)
    return out.reshape(B, nh * hd)
