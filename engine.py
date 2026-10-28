"""A small LLM inference engine with the canonical pieces of a modern serving stack.

  * a Llama-style decoder (RMSNorm, RoPE, grouped-query attention, SwiGLU) with fused QKV and gate/up
  * a PAGED KV cache (vLLM / PagedAttention): fixed-size blocks, a free list, per-sequence block tables
  * CONTINUOUS batching (Orca): requests join and leave the batch at every step
  * preemption by recomputation when the cache runs out of blocks
  * a step-by-step trace, so a run can be replayed later

Weights come from a Hugging Face LlamaForCausalLM, so correctness can be checked token for token against
`model.generate`. Attention is written in plain PyTorch (gather the blocks, mask, SDPA). It is the readable
reference version; a fused kernel is the obvious next step.
"""
import math
import time
from collections import deque
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


def _rope_theta(cfg):
    t = getattr(cfg, "rope_theta", None)
    if t is None:
        rp = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None) or {}
        t = rp.get("rope_theta", 10000.0)
    return float(t)


class Model:
    """Functional Llama forward pass over flattened tokens, with the KV cache passed in by the caller."""

    def __init__(self, hf_model, device="cpu", dtype=torch.float32, max_pos=None, fused=False):
        self.fused = fused
        if fused:
            import fused_kernels as kernels                                           # Triton; needs a C compiler to build its launcher
            self.K = kernels
        cfg = hf_model.config
        self.nl, self.nh, self.nkv = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads
        self.hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.nh
        self.eps, self.vocab, self.device, self.dtype = cfg.rms_norm_eps, cfg.vocab_size, device, dtype
        sd = {k: v.detach().to(device=device, dtype=dtype) for k, v in hf_model.state_dict().items()}
        self.embed, self.norm = sd["model.embed_tokens.weight"], sd["model.norm.weight"]
        self.lm_head = sd.get("lm_head.weight", self.embed)
        self.layers = []
        for i in range(self.nl):
            p = f"model.layers.{i}."
            self.layers.append({
                "ln1": sd[p + "input_layernorm.weight"], "ln2": sd[p + "post_attention_layernorm.weight"],
                "wqkv": torch.cat([sd[p + "self_attn.q_proj.weight"], sd[p + "self_attn.k_proj.weight"], sd[p + "self_attn.v_proj.weight"]], 0),
                "wo": sd[p + "self_attn.o_proj.weight"],
                "wgu": torch.cat([sd[p + "mlp.gate_proj.weight"], sd[p + "mlp.up_proj.weight"]], 0),
                "wd": sd[p + "mlp.down_proj.weight"],
            })
        mp = max_pos or cfg.max_position_embeddings
        inv = 1.0 / (_rope_theta(cfg) ** (torch.arange(0, self.hd, 2, dtype=torch.float32) / self.hd))
        f = torch.outer(torch.arange(mp, dtype=torch.float32), inv)
        emb = torch.cat([f, f], -1)
        self.cos, self.sin = emb.cos().to(device=device, dtype=dtype), emb.sin().to(device=device, dtype=dtype)

    def _rms(self, x, w):
        x32 = x.float()
        return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * w

    def _rope(self, x, pos):                                   # x: [T, heads, hd]
        c, s = self.cos[pos][:, None, :], self.sin[pos][:, None, :]
        h = self.hd // 2
        rot = torch.cat([-x[..., h:], x[..., :h]], -1)
        return x * c + rot * s

    def forward_fused(self, ids, pos, slots, k_cache, v_cache, mode, tables=None, lens=None, max_blocks=None, block_size=16):
        """Same math as `forward`, with the fused Triton kernels. Returns the final normed hidden states [T, hidden]."""
        K = self.K
        x = self.embed[ids]
        res, h = K.add_rmsnorm(x, None, self.layers[0]["ln1"], self.eps)
        for li, L in enumerate(self.layers):
            q, k, v = K.rope_cache(h @ L["wqkv"].T, self.cos, self.sin, pos, slots, k_cache[li], v_cache[li], self.nh, self.nkv, self.hd)
            a = K.flash_prefill(q, k, v) if mode == "prefill" else K.paged_decode(q, k_cache[li], v_cache[li], tables, lens, block_size, max_blocks)
            res, h = K.add_rmsnorm(a @ L["wo"].T, res, L["ln2"], self.eps)
            nxt = self.layers[li + 1]["ln1"] if li + 1 < self.nl else self.norm
            res, h = K.add_rmsnorm(K.swiglu(h @ L["wgu"].T) @ L["wd"].T, res, nxt, self.eps)
        return h

    def forward(self, ids, pos, slots, k_cache, v_cache, attend):
        """ids/pos/slots: [T]. `slots` are flat cache positions to write K/V into. `attend(layer, q, k, v)` returns [T, nh*hd]."""
        x = self.embed[ids]
        for li, L in enumerate(self.layers):
            h = self._rms(x, L["ln1"])
            qkv = h @ L["wqkv"].T
            q, k, v = qkv.split([self.nh * self.hd, self.nkv * self.hd, self.nkv * self.hd], -1)
            q = self._rope(q.view(-1, self.nh, self.hd), pos)
            k = self._rope(k.view(-1, self.nkv, self.hd), pos)
            v = v.view(-1, self.nkv, self.hd)
            k_cache[li].view(-1, self.nkv, self.hd)[slots] = k      # write this step's K/V into the paged cache
            v_cache[li].view(-1, self.nkv, self.hd)[slots] = v
            x = x + attend(li, q, k, v) @ L["wo"].T
            h = self._rms(x, L["ln2"])
            g, u = (h @ L["wgu"].T).chunk(2, -1)
            x = x + (F.silu(g) * u) @ L["wd"].T
        return self._rms(x, self.norm) @ self.lm_head.T


@dataclass
class Request:
    id: int
    prompt: list
    max_new: int
    eos: int = None
    arrival: float = 0.0
    out: list = field(default_factory=list)
    block_table: list = field(default_factory=list)
    t_first: float = None
    t_done: float = None
    preemptions: int = 0

    @property
    def tokens(self):
        return self.prompt + self.out


class Engine:
    def __init__(self, model, num_blocks=256, block_size=16, max_seqs=32, max_prefill_tokens=4096):
        self.m, self.B, self.num_blocks, self.max_seqs, self.max_prefill = model, block_size, num_blocks, max_seqs, max_prefill_tokens
        shape = (model.nl, num_blocks, block_size, model.nkv, model.hd)
        self.k_cache = torch.zeros(shape, device=model.device, dtype=model.dtype)
        self.v_cache = torch.zeros(shape, device=model.device, dtype=model.dtype)
        self.free = deque(range(num_blocks))
        self.pending, self.waiting, self.running, self.finished = [], deque(), [], []
        self.trace, self.step_no, self.t0, self.n_preempt = [], 0, None, 0

    # ---------------------------------------------------------------- API
    def add_request(self, prompt, max_new, eos=None, arrival=0.0):
        r = Request(id=len(self.pending) + len(self.waiting) + len(self.running) + len(self.finished), prompt=list(prompt), max_new=max_new, eos=eos, arrival=arrival)
        if arrival > 0:
            self.pending.append(r)
            self.pending.sort(key=lambda x: x.arrival)
        else:
            self.waiting.append(r)
        return r

    def run(self, clock=time.perf_counter):
        self.t0 = clock()
        while self.pending or self.waiting or self.running:
            now = clock() - self.t0
            while self.pending and self.pending[0].arrival <= now:          # open-loop arrivals
                self.waiting.append(self.pending.pop(0))
            if not self.waiting and not self.running:
                time.sleep(max(0.0, self.pending[0].arrival - now))
                continue
            self.step(clock)
        return self.finished

    # ---------------------------------------------------------------- scheduling
    def _need_blocks(self, n_tokens):
        return -(-n_tokens // self.B)

    def _free_seq(self, r):
        self.free.extend(r.block_table)
        r.block_table = []

    def _preempt_one(self):
        """Out of blocks: evict the most recently admitted sequence and requeue it to be recomputed."""
        victim = self.running.pop()
        self._free_seq(victim)
        victim.preemptions += 1
        self.n_preempt += 1
        self.waiting.appendleft(victim)
        return victim

    def step(self, clock=time.perf_counter):
        now = clock() - self.t0
        # 1. admit: prefill one waiting request if it fits (prefill has priority, as in vLLM's default policy)
        if self.waiting and len(self.running) < self.max_seqs:
            r = self.waiting[0]
            need = self._need_blocks(len(r.tokens) + 1)
            if len(r.tokens) <= self.max_prefill and len(self.free) >= need:
                self.waiting.popleft()
                self._prefill(r, clock)
                return self._log("prefill", [r.id], len(r.tokens), clock)
        # 2. otherwise decode every running sequence one token
        if self.running:
            batch = self._reserve_decode_slots()
            if batch:
                self._decode(batch, clock)
                return self._log("decode", [r.id for r in batch], len(batch), clock)
        if self.waiting and not self.running:
            raise RuntimeError("a single request needs more cache blocks than exist")

    def _reserve_decode_slots(self):
        """Make sure each running sequence has a block for the position it is about to write; preempt if not."""
        i = 0
        while i < len(self.running):
            r = self.running[i]
            idx = (len(r.tokens) - 1) // self.B
            if idx >= len(r.block_table):
                while not self.free:
                    if self._preempt_one() is r:
                        break
                if r not in self.running:
                    continue                        # r itself was evicted; recheck the same index
                r.block_table.append(self.free.popleft())
            i += 1
        return list(self.running)

    # ---------------------------------------------------------------- compute
    def _prefill(self, r, clock):
        toks = r.tokens
        L = len(toks)
        r.block_table = [self.free.popleft() for _ in range(self._need_blocks(L))]
        pos = torch.arange(L, device=self.m.device)
        bt = torch.tensor(r.block_table, device=self.m.device)
        slots = bt[pos // self.B] * self.B + pos % self.B
        rep = self.m.nh // self.m.nkv

        def attend(li, q, k, v):                       # causal attention over this prompt only
            qh, kh, vh = q.transpose(0, 1)[None], k.repeat_interleave(rep, 1).transpose(0, 1)[None], v.repeat_interleave(rep, 1).transpose(0, 1)[None]
            return F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)[0].transpose(0, 1).reshape(L, -1)

        with torch.no_grad():
            if self.m.fused:
                h = self.m.forward_fused(torch.tensor(toks, device=self.m.device), pos, slots, self.k_cache, self.v_cache, "prefill")
                logits = h[-1:] @ self.m.lm_head.T                     # only the last position needs logits
            else:
                logits = self.m.forward(torch.tensor(toks, device=self.m.device), pos, slots, self.k_cache, self.v_cache, attend)
        self._append(r, int(logits[-1].argmax()), clock)
        if not self._done(r, clock):
            self.running.append(r)

    def _decode(self, batch, clock):
        dev, B = self.m.device, self.B
        lens = torch.tensor([len(r.tokens) for r in batch], device=dev)             # includes the token being fed
        pos = lens - 1
        mb = max(len(r.block_table) for r in batch)
        tables = torch.tensor([r.block_table + [0] * (mb - len(r.block_table)) for r in batch], device=dev)
        slots = tables[torch.arange(len(batch), device=dev), pos // B] * B + pos % B
        ids = torch.tensor([r.tokens[-1] for r in batch], device=dev)
        S = mb * B
        mask = (torch.arange(S, device=dev)[None, :] < lens[:, None])[:, None, None, :]
        rep = self.m.nh // self.m.nkv

        def attend(li, q, k, v):                       # PagedAttention in plain PyTorch: gather each sequence's blocks
            kk = self.k_cache[li][tables].reshape(len(batch), S, self.m.nkv, self.m.hd)
            vv = self.v_cache[li][tables].reshape(len(batch), S, self.m.nkv, self.m.hd)
            kk, vv = kk.repeat_interleave(rep, 2).transpose(1, 2), vv.repeat_interleave(rep, 2).transpose(1, 2)
            return F.scaled_dot_product_attention(q[:, :, None, :], kk, vv, attn_mask=mask)[:, :, 0, :].reshape(len(batch), -1)

        with torch.no_grad():
            if self.m.fused:
                h = self.m.forward_fused(ids, pos, slots, self.k_cache, self.v_cache, "decode", tables.to(torch.int32), lens.to(torch.int32), mb, B)
                logits = h @ self.m.lm_head.T
            else:
                logits = self.m.forward(ids, pos, slots, self.k_cache, self.v_cache, attend)
        nxt = logits.argmax(-1).tolist()
        for r, t in zip(list(batch), nxt):
            self._append(r, t, clock)
            if self._done(r, clock):
                self.running.remove(r)

    def _append(self, r, tok, clock):
        r.out.append(tok)
        if r.t_first is None:
            r.t_first = clock() - self.t0

    def _done(self, r, clock):
        if len(r.out) >= r.max_new or (r.eos is not None and r.out[-1] == r.eos):
            r.t_done = clock() - self.t0
            self._free_seq(r)
            self.finished.append(r)
            return True
        return False

    def _log(self, kind, ids, n, clock):
        self.step_no += 1
        self.trace.append({"step": self.step_no, "t": round(clock() - self.t0, 5), "kind": kind, "ids": ids, "n": n,
                           "running": len(self.running), "waiting": len(self.waiting),
                           "blocks_used": self.num_blocks - len(self.free), "blocks_total": self.num_blocks, "preempted": self.n_preempt})
