"""Benchmark the engine against Hugging Face static batching on the same synthetic workload.

    python3 bench.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --out results/4060_tinyllama.json

Two experiments:
  offline : every request is waiting at t=0 (throughput)
  online  : requests arrive as a Poisson process (latency under load)

Prompts are random token ids and every request runs for exactly its target length (EOS is ignored), so both
systems do the same useful work. Everything is greedy.
"""
import argparse
import json
import math
import platform
import random
import time

import torch
from transformers import AutoModelForCausalLM

from engine import Engine, Model


def lognorm(rng, lo, hi):
    mu, sig = math.log(math.sqrt(lo * hi)), math.log(hi / lo) / 4
    return int(min(hi, max(lo, rng.lognormvariate(mu, sig))))


def workload(n, seed, vocab, plen, olen, rate=None):
    rng, t, out = random.Random(seed), 0.0, []
    for i in range(n):
        if rate:
            t += rng.expovariate(rate)
        L = lognorm(rng, *plen)
        out.append({"id": i, "prompt_len": L, "out_len": lognorm(rng, *olen), "arrival": round(t, 4),
                    "prompt": [rng.randrange(100, vocab - 1) for _ in range(L)]})
    return out


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))] if xs else None


# ------------------------------------------------------------------ Hugging Face static batching
def run_hf_static(hf, reqs, batch_size, pad_id, device):
    """Take requests in arrival order, `batch_size` at a time, left-pad, generate until the longest one is done."""
    t0, done, batches, clock = time.perf_counter(), {}, [], 0.0
    i = 0
    while i < len(reqs):
        group = reqs[i:i + batch_size]
        i += len(group)
        now = time.perf_counter() - t0
        if group[-1]["arrival"] > now:                       # a static batch waits for its last member
            time.sleep(group[-1]["arrival"] - now)
        start = time.perf_counter() - t0
        L = max(r["prompt_len"] for r in group)
        ids = torch.full((len(group), L), pad_id, dtype=torch.long)
        mask = torch.zeros(len(group), L, dtype=torch.long)
        for j, r in enumerate(group):
            ids[j, L - r["prompt_len"]:] = torch.tensor(r["prompt"])
            mask[j, L - r["prompt_len"]:] = 1
        mx = max(r["out_len"] for r in group)
        with torch.no_grad():
            hf.generate(input_ids=ids.to(device), attention_mask=mask.to(device), max_new_tokens=mx, min_new_tokens=mx,
                        do_sample=False, pad_token_id=pad_id)
        torch.cuda.synchronize()
        end = time.perf_counter() - t0
        batches.append({"start": round(start, 4), "end": round(end, 4), "ids": [r["id"] for r in group],
                        "padded_prompt_len": L, "decode_steps": mx, "useful_tokens": sum(r["out_len"] for r in group),
                        "computed_tokens": mx * len(group)})
        for r in group:
            done[r["id"]] = end
    return done, batches, time.perf_counter() - t0


# ------------------------------------------------------------------ our engine
def run_engine(model, reqs, num_blocks, block_size, max_seqs):
    eng = Engine(model, num_blocks=num_blocks, block_size=block_size, max_seqs=max_seqs)
    for r in reqs:
        eng.add_request(r["prompt"], r["out_len"], arrival=r["arrival"])
    t = time.perf_counter()
    eng.run()
    torch.cuda.synchronize()
    return eng, time.perf_counter() - t


def summarize(reqs, finish, first=None, wall=None):
    useful = sum(r["out_len"] for r in reqs)
    lat = [finish[r["id"]] - r["arrival"] for r in reqs]
    s = {"wall_s": round(wall, 3), "useful_tokens": useful, "tokens_per_s": round(useful / wall, 1),
         "latency_mean_s": round(sum(lat) / len(lat), 3), "latency_p50_s": round(pct(lat, 50), 3), "latency_p95_s": round(pct(lat, 95), 3)}
    if first:
        ttft = [first[r["id"]] - r["arrival"] for r in reqs]
        s.update({"ttft_mean_s": round(sum(ttft) / len(ttft), 3), "ttft_p50_s": round(pct(ttft, 50), 3), "ttft_p95_s": round(pct(ttft, 95), 3)})
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--rate", type=float, default=2.0, help="online arrival rate, requests per second")
    ap.add_argument("--static-batches", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--max-seqs", type=int, default=32)
    ap.add_argument("--num-blocks", type=int, default=4096)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--fused", action="store_true", help="use the Triton kernels (needs a C compiler)")
    ap.add_argument("--out", default="results/run.json")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    dtype = getattr(torch, a.dtype)
    hf = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).to(a.device).eval()
    model = Model(hf, device=a.device, dtype=dtype, max_pos=4096, fused=a.fused)
    pad = hf.config.eos_token_id if hf.config.eos_token_id is not None else 0
    env = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "python": platform.python_version(),
           "model": a.model, "dtype": a.dtype, "block_size": a.block_size, "num_blocks": a.num_blocks, "fused_kernels": a.fused,
           "date": time.strftime("%Y-%m-%d")}
    print(env, flush=True)

    # warm up kernels and allocators
    w = workload(4, 123, model.vocab, (16, 32), (8, 12))
    run_engine(model, w, 256, a.block_size, 4)
    run_hf_static(hf, w, 4, pad, a.device)

    result = {"env": env, "experiments": {}}
    for name, rate in (("offline", None), ("online", a.rate)):
        reqs = workload(a.n, 7, model.vocab, (16, 256), (16, 128), rate)
        exp = {"rate": rate, "requests": [{k: r[k] for k in ("id", "prompt_len", "out_len", "arrival")} for r in reqs], "systems": {}}
        torch.cuda.reset_peak_memory_stats()
        eng, wall = run_engine(model, reqs, a.num_blocks, a.block_size, a.max_seqs)
        fin = {r.id: r.t_done for r in eng.finished}
        first = {r.id: r.t_first for r in eng.finished}
        peak = torch.cuda.max_memory_allocated() / 2**30
        exp["systems"]["engine"] = {"summary": {**summarize(reqs, fin, first, wall), "preemptions": eng.n_preempt, "peak_gpu_gb": round(peak, 2)},
                                    "per_request": [{"id": r.id, "first": round(r.t_first, 4), "done": round(r.t_done, 4), "preemptions": r.preemptions} for r in sorted(eng.finished, key=lambda x: x.id)],
                                    "trace": eng.trace}
        print(name, "engine", exp["systems"]["engine"]["summary"], flush=True)
        for G in a.static_batches:
            torch.cuda.reset_peak_memory_stats()
            fin, batches, wall = run_hf_static(hf, reqs, G, pad, a.device)
            peak = torch.cuda.max_memory_allocated() / 2**30
            useful = sum(b["useful_tokens"] for b in batches)
            computed = sum(b["computed_tokens"] for b in batches)
            exp["systems"][f"hf_static_{G}"] = {"summary": {**summarize(reqs, fin, None, wall), "peak_gpu_gb": round(peak, 2),
                                                           "wasted_decode_fraction": round(1 - useful / computed, 3)}, "batches": batches}
            print(name, f"hf_static_{G}", exp["systems"][f"hf_static_{G}"]["summary"], flush=True)
        result["experiments"][name] = exp

    # agreement with Hugging Face on a few requests, batch size 1 (fp16 can differ on near ties; this reports how often)
    chk = workload(6, 99, model.vocab, (16, 64), (24, 24))
    eng, _ = run_engine(model, chk, 512, a.block_size, 6)
    out = {r.id: r.out for r in eng.finished}
    same = 0
    for r in chk:
        with torch.no_grad():
            ref = hf.generate(torch.tensor([r["prompt"]], device=a.device), max_new_tokens=24, min_new_tokens=24, do_sample=False, pad_token_id=pad)[0, r["prompt_len"]:].tolist()
        same += int(ref == out[r["id"]])
    result["agreement_with_hf"] = {"requests": len(chk), "identical_24_token_outputs": same, "dtype": a.dtype}
    print("agreement", result["agreement_with_hf"])
    import os
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(result, open(a.out, "w"), separators=(",", ":"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
