"""Each fused kernel against a plain-PyTorch reference computed in float32.

    python3 test_kernels.py        (needs a CUDA GPU and Triton)
"""
import math

import torch
import torch.nn.functional as F

import fused_kernels as K

assert torch.cuda.is_available(), "needs a GPU"
dev, dt = "cuda", torch.float16
torch.manual_seed(0)


def close(name, a, b, atol, rtol=1e-2):
    err = (a.float() - b.float()).abs().max().item()
    ok = torch.allclose(a.float(), b.float(), atol=atol, rtol=rtol)
    print(("ok   " if ok else "FAIL ") + f"{name}: max abs err {err:.2e}")
    assert ok, name


# 1. add + rmsnorm
T, N, eps = 37, 2048, 1e-5
x, r, w = (torch.randn(T, N, device=dev, dtype=dt), torch.randn(T, N, device=dev, dtype=dt), torch.rand(N, device=dev, dtype=dt) + 0.5)
s = (x + r).float()
ref = ((s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + eps)).to(dt) * w)
res, out = K.add_rmsnorm(x, r, w, eps)
close("add_rmsnorm  (new residual)", res, x + r, 1e-3)
close("add_rmsnorm  (normed)", out, ref, 2e-2)
_, out2 = K.add_rmsnorm(x, None, w, eps)
close("rmsnorm      (no residual)", out2, ((x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)).to(dt) * w), 2e-2)

# 2. rope + cache write
nh, nkv, hd, maxpos, blocks, bs = 32, 4, 64, 512, 8, 16
T = 23
qkv = torch.randn(T, (nh + 2 * nkv) * hd, device=dev, dtype=dt)
inv = 1.0 / (10000.0 ** (torch.arange(0, hd, 2, dtype=torch.float32, device=dev) / hd))
f = torch.outer(torch.arange(maxpos, dtype=torch.float32, device=dev), inv)
cos, sin = torch.cat([f, f], -1).cos().to(dt), torch.cat([f, f], -1).sin().to(dt)
pos = torch.randint(0, maxpos, (T,), device=dev)
slots = torch.randperm(blocks * bs, device=dev)[:T]
kc, vc = torch.zeros(blocks, bs, nkv, hd, device=dev, dtype=dt), torch.zeros(blocks, bs, nkv, hd, device=dev, dtype=dt)
q, k, v = K.rope_cache(qkv, cos, sin, pos, slots, kc, vc, nh, nkv, hd)


def rot(x, p):
    c, s_ = cos[p][:, None, :].float(), sin[p][:, None, :].float()
    h = hd // 2
    return x.float() * c + torch.cat([-x.float()[..., h:], x.float()[..., :h]], -1) * s_


qr, kr, vr = qkv[:, :nh * hd].view(T, nh, hd), qkv[:, nh * hd:(nh + nkv) * hd].view(T, nkv, hd), qkv[:, (nh + nkv) * hd:].view(T, nkv, hd)
close("rope_cache   q", q, rot(qr, pos), 2e-2)
close("rope_cache   k", k, rot(kr, pos), 2e-2)
close("rope_cache   v", v, vr, 0)
close("rope_cache   k in cache", kc.view(-1, nkv, hd)[slots], rot(kr, pos), 2e-2)
close("rope_cache   v in cache", vc.view(-1, nkv, hd)[slots], vr, 0)

# 3. swiglu
gu = torch.randn(19, 2 * 5632, device=dev, dtype=dt)
g, u = gu.float().chunk(2, -1)
close("swiglu", K.swiglu(gu), F.silu(g) * u, 2e-2)

# 4. flash prefill (causal, GQA), several lengths including ones that are not a multiple of the block
for L in (1, 7, 64, 100, 333):
    q, k, v = (torch.randn(L, nh, hd, device=dev, dtype=dt) * 0.5, torch.randn(L, nkv, hd, device=dev, dtype=dt) * 0.5, torch.randn(L, nkv, hd, device=dev, dtype=dt))
    ref = F.scaled_dot_product_attention(q.transpose(0, 1)[None].float(), k.repeat_interleave(nh // nkv, 1).transpose(0, 1)[None].float(),
                                         v.repeat_interleave(nh // nkv, 1).transpose(0, 1)[None].float(), is_causal=True)[0].transpose(0, 1).reshape(L, -1)
    close(f"flash_prefill L={L}", K.flash_prefill(q, k, v), ref, 2e-2)

# 5. paged decode over ragged lengths, scattered blocks, GQA, with and without split-K
num_blocks, bs = 200, 16
kc, vc = torch.randn(num_blocks, bs, nkv, hd, device=dev, dtype=dt), torch.randn(num_blocks, bs, nkv, hd, device=dev, dtype=dt)
for lens_list in ([1], [5, 16, 17, 100], [300, 33, 1, 250, 64, 9, 128, 200]):
    B = len(lens_list)
    lens = torch.tensor(lens_list, device=dev, dtype=torch.int32)
    mb = max(math.ceil(n / bs) for n in lens_list)
    perm = torch.randperm(num_blocks, device=dev)
    tables = torch.zeros(B, mb, device=dev, dtype=torch.int32)
    for i, n in enumerate(lens_list):
        nb = math.ceil(n / bs)
        tables[i, :nb] = perm[i * 20: i * 20 + nb].to(torch.int32)
    q = torch.randn(B, nh, hd, device=dev, dtype=dt) * 0.5
    ref = torch.empty(B, nh * hd, device=dev)
    for i, n in enumerate(lens_list):
        kk = kc[tables[i, : math.ceil(n / bs)].long()].reshape(-1, nkv, hd)[:n].float()
        vv = vc[tables[i, : math.ceil(n / bs)].long()].reshape(-1, nkv, hd)[:n].float()
        kk, vv = kk.repeat_interleave(nh // nkv, 1).transpose(0, 1), vv.repeat_interleave(nh // nkv, 1).transpose(0, 1)
        ref[i] = F.scaled_dot_product_attention(q[i].float()[:, None, :], kk, vv)[:, 0, :].reshape(-1)
    for ns in (1, 4, None):
        close(f"paged_decode lens={lens_list} splits={ns}", K.paged_decode(q, kc, vc, tables, lens, bs, mb, ns), ref, 2e-2)
print("all kernel tests passed")
