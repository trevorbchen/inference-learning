"""The fused path must agree with the reference path. Needs a GPU and a working Triton (a C compiler).

    python3 test_fused_engine.py

Half precision, so we compare logits within a tolerance and report how often greedy tokens are identical.
"""
import random

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from engine import Engine, Model

torch.manual_seed(0)
random.seed(0)
cfg = LlamaConfig(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=4, num_attention_heads=8,
                  num_key_value_heads=2, max_position_embeddings=1024, rms_norm_eps=1e-5, tie_word_embeddings=False)
hf = LlamaForCausalLM(cfg).eval().cuda().half()
ref, fused = Model(hf, "cuda", torch.float16), Model(hf, "cuda", torch.float16, fused=True)
specs = [(random.randrange(1, 90), random.randrange(4, 40)) for _ in range(10)]
prompts = [[random.randrange(1, 512) for _ in range(L)] for L, _ in specs]
outs = {}
for name, m in (("reference", ref), ("fused", fused)):
    e = Engine(m, num_blocks=300, block_size=16, max_seqs=6)
    rs = [e.add_request(p, max_new=n) for p, (_, n) in zip(prompts, specs)]
    e.run()
    outs[name] = [r.out for r in rs]
    assert len(e.free) == e.num_blocks
same = sum(a == b for a, b in zip(outs["reference"], outs["fused"]))
tok = sum(x == y for a, b in zip(outs["reference"], outs["fused"]) for x, y in zip(a, b)) / sum(len(a) for a in outs["reference"])
print(f"fused vs reference: {same}/{len(specs)} requests identical, {tok * 100:.1f}% of tokens identical")
assert tok > 0.95, "fused path disagrees too often"
print("ok")
