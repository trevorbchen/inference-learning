# tiny inference engine

A small LLM serving engine with the canonical pieces: a Llama-style decoder, a **paged KV cache**,
**continuous batching**, preemption by recomputation, and fused **Triton** kernels (add+RMSNorm, RoPE + cache write,
SwiGLU, FlashAttention-2 prefill, PagedAttention-v2 decode). Weights come from a Hugging Face `LlamaForCausalLM`.

    python3 test_engine.py          # CPU, no downloads: token-for-token vs Hugging Face generate
    python3 test_kernels.py         # GPU + Triton: every kernel vs a float32 reference
    python3 test_fused_engine.py    # GPU + Triton: fused path vs reference path
    python3 bench.py --out results/run.json [--fused]

Greedy decoding only. Llama architecture only (no QKV bias), so Qwen2 would need a small change.

## Running on shared GPUs

`free_gpus.sh` defines "free": no compute process, under 1 GiB used, under 5% utilization, for three samples in a row,
plus 15 GiB of free disk. `watch_free_gpus.sh` polls ml-login6/7 read-only. `run_on_a100.sh <host> <gpu>` refuses to start
on anything else, pins the run with CUDA_VISIBLE_DEVICES, and removes its model cache afterwards.
