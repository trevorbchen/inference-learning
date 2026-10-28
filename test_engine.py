"""Correctness tests. Every claim the engine makes is checked token for token against Hugging Face.

    python3 test_engine.py

Runs on CPU in float32 with a tiny random Llama, so it needs no downloads and no GPU.
"""
import random

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from engine import Engine, Model

torch.manual_seed(0)
random.seed(0)
cfg = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=512, rms_norm_eps=1e-5, tie_word_embeddings=False)
hf = LlamaForCausalLM(cfg).eval()
model = Model(hf)


def hf_greedy(prompt, n):
    with torch.no_grad():
        out = hf.generate(torch.tensor([prompt]), max_new_tokens=n, do_sample=False, pad_token_id=0, eos_token_id=None)
    return out[0, len(prompt):].tolist()


# 1. prefill logits match the reference
prompt = [random.randrange(1, 128) for _ in range(11)]
with torch.no_grad():
    ref = hf(torch.tensor([prompt])).logits[0, -1]
eng = Engine(model, num_blocks=16, block_size=4)
r = eng.add_request(prompt, max_new=1)
eng.run()
with torch.no_grad():
    ours = model.forward(torch.tensor(prompt), torch.arange(11), torch.arange(11), torch.zeros(3, 4, 4, 2, 16), torch.zeros(3, 4, 4, 2, 16),
                         lambda li, q, k, v: torch.nn.functional.scaled_dot_product_attention(
                             q.transpose(0, 1)[None], k.repeat_interleave(2, 1).transpose(0, 1)[None], v.repeat_interleave(2, 1).transpose(0, 1)[None],
                             is_causal=True)[0].transpose(0, 1).reshape(11, -1))[-1]
assert torch.allclose(ref, ours, atol=1e-4), (ref - ours).abs().max()
print("ok  prefill logits match HF (max abs diff %.2e)" % (ref - ours).abs().max())

# 2. one request, many decode steps through the paged cache
for L, N in [(1, 6), (5, 12), (16, 9), (23, 20)]:
    p = [random.randrange(1, 128) for _ in range(L)]
    e = Engine(model, num_blocks=32, block_size=4)
    q = e.add_request(p, max_new=N)
    e.run()
    assert q.out == hf_greedy(p, N), (L, N, q.out, hf_greedy(p, N))
print("ok  single-request greedy decoding matches HF (prompt lengths 1, 5, 16, 23)")

# 3. continuous batching: many requests of different lengths in flight at once
specs = [(random.randrange(1, 20), random.randrange(4, 24)) for _ in range(9)]
prompts = [[random.randrange(1, 128) for _ in range(L)] for L, _ in specs]
e = Engine(model, num_blocks=200, block_size=4, max_seqs=4)
reqs = [e.add_request(p, max_new=n) for p, (_, n) in zip(prompts, specs)]
e.run()
for r, p, (_, n) in zip(reqs, prompts, specs):
    assert r.out == hf_greedy(p, n), r.id
assert len(e.free) == e.num_blocks, "blocks leaked"
batch_sizes = [t["n"] for t in e.trace if t["kind"] == "decode"]
assert max(batch_sizes) > 1, "never batched"
print("ok  continuous batching: 9 requests, max batch %d, all outputs match HF, no leaked blocks" % max(batch_sizes))

# 4. memory pressure: too few blocks, so the engine has to preempt and recompute
e = Engine(model, num_blocks=14, block_size=4, max_seqs=6)
reqs = [e.add_request(p, max_new=n) for p, (_, n) in zip(prompts, specs)]
e.run()
assert e.n_preempt > 0, "expected preemption"
for r, p, (_, n) in zip(reqs, prompts, specs):
    assert r.out == hf_greedy(p, n), ("preempted run diverged", r.id)
assert len(e.free) == e.num_blocks
print("ok  under memory pressure: %d preemptions, outputs still match HF, no leaked blocks" % e.n_preempt)

# 5. end-of-sequence handling and block reuse across requests
p = [3, 9, 27]
ref_tokens = hf_greedy(p, 12)
eos = ref_tokens[4]
cut = ref_tokens[: ref_tokens.index(eos) + 1]
e = Engine(model, num_blocks=8, block_size=4)
q = e.add_request(p, max_new=12, eos=eos)
e.run()
assert q.out == cut, (q.out, cut)
print("ok  stops at the end-of-sequence token")
# 6. open-loop arrivals: requests show up over time, and no request is served before it arrives
p3 = [[random.randrange(1, 128) for _ in range(6)] for _ in range(3)]
e = Engine(model, num_blocks=64, block_size=4, max_seqs=4)
qs = [e.add_request(p, max_new=8, arrival=a) for p, a in zip(p3, [0.0, 0.08, 0.16])]
e.run()
for q, p in zip(qs, p3):
    assert q.out == hf_greedy(p, 8)
    assert q.t_first >= q.arrival, (q.arrival, q.t_first)
print("ok  open-loop arrivals: later requests are served only after they arrive, outputs still match HF")
print("all tests passed")
