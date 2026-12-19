# muse-glimmer-170hx

How to run [Muse-Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) fast on a
**CMP 170HX** (GA100, sm80, 80 GB HBM2e), with refusals reduced by
[LiberShift](https://github.com/akumaburn/LiberShift) and weights and activations in INT8 (W8A8).
Every step and every number below was run and measured on one card power-limited to 175 W, except the
**Current** section, measured at 200 W.

Ready-made checkpoints:

| | |
|---|---|
| [Dissuade3/Muse-Glimmer-1.5-30B-LiberShift-W8A8-INT8](https://huggingface.co/Dissuade3/Muse-Glimmer-1.5-30B-LiberShift-W8A8-INT8) | LiberShift + W8A8 INT8 with `down_proj` BF16, 39 GB (the recipe's quality variant) |
| [Dissuade3/Muse-Glimmer-1.5-30B-LiberShift](https://huggingface.co/Dissuade3/Muse-Glimmer-1.5-30B-LiberShift) | LiberShift, BF16, 56 GB |
| [Dissuade3/Muse-Glimmer-1.5-30B-W8A8-INT8](https://huggingface.co/Dissuade3/Muse-Glimmer-1.5-30B-W8A8-INT8) | W8A8 INT8 without LiberShift, 39 GB |

## Why INT8 W8A8 on this card

Prefill on a 175 W CMP 170HX is power-bound, not compute-bound: under a sustained BF16 GEMM the card sits on
its power cap with the SM clock at about 570 MHz of 1,695. Sustained GEMM throughput measured on the card
at the cap:

| | TOPS |
|---|---|
| BF16 | 140 |
| INT8 (`cutlass_scaled_mm`, vLLM's W8A8 path) | 232 |

FP8 checkpoints don't help here: sm80 has no FP8 tensor cores, so vLLM runs them weight-only (W8A16) and
prefill still runs on BF16 tensor cores. INT8 W8A8 does more work per watt.

## Current

The 200 W configuration uses DFlash-2 with four draft tokens, SageAttention with FP16
P·V accumulation and a block-sparse prefix for long prompts.

| One user | Dense Sage FP16 | Two tiers | Three tiers (current) |
|---|---:|---:|---:|
| 128K | 36.05 s | 32.91 s | **32.69 s** |
| 256K | 88.71 s | 72.12 s | **69.57 s** |

The third tier reduced time to first token at 256K by 3.5% versus two tiers and
21.6% versus dense Sage. These are separate runs with two random 128K prompts
and one 256K prompt per configuration. The 128K control ends before the third
tier takes effect.

All three configurations recovered **24/24** passphrases at 12 depths each in
120K and 240K tokens of source code. On a 200K prompt, mean NLL from position
32,768 was 0.509256 with three tiers versus 0.507676 with dense Sage (+0.311%).
From position 131,072 the difference was +0.053%. See the [three-tier results](results/ab-k1875.txt),
[two-tier results](results/ab-tier.txt) and [earlier 50% results](results/ab-tail50.txt).

| Prefix tokens before the chunk | Fraction of ranked key blocks selected |
|---|---:|
| 32,768–98,303 | 37.5% |
| 98,304–131,071 | 25% |
| 131,072 and above | 18.75% |

Each 128-row query block ranks 128-token key blocks by mean-pooled query/key
dot product, taking the maximum across query heads sharing each KV head.
Each query block also keeps the first block and last 32 blocks (4,096 tokens).
Query blocks touching the final 256 rows of a chunk attend to the entire prefix.
These safeguards increase actual retention above the stated fractions.

FlashInfer handles aligned prefixes and chunks with its fixed-block wrapper,
stacking KV heads along the sequence axis with separate block indices per head.
Partial blocks use the variable-block wrapper. SageAttention handles the causal
diagonal. Set `VLLM_SAGE_SPARSE_KEEP` to `"1.0"` and recreate the container for
dense Sage. For sparse settings the environment variable sets the initial
fraction. The patch caps it at 25% and then 18.75% at the thresholds above.

Earlier dense measurements at 200 W with DFlash-2 and random prompts
(`results/bench-recipe-200w-sage.txt`) cover short prompts and decode.
The decode benchmark stays below the sparse prefix threshold.

| | 1 user | 4 users | 8 users |
|---|---|---|---|
| decode (1,024 in, 512 out) | **102.7 tok/s** | **310.5** | **492.8** |
| TPOT mean | 9.3 ms | 11.2 ms | 14.5 ms |

Earlier dense Sage prefill with FP32 accumulation

| prompt | 8K | 32K | 64K | 128K |
|---|---|---|---|---|
| time to first token | 1.75 s | 7.48 s | 16.1 s | 37.1 s |
| prefill | 4,678 tok/s | 4,380 | 4,058 | 3,537 |

At 200 W the card averages 922 MHz under load (798 MHz at 175 W); 175 → 200 W alone is +17% at 1 user and
−15% time to first token at 128K. Short power spikes reach about 300 W.

In the dense baseline (`serve/sage-prefill.patch`), the 13 full-attention layers switch from FlashInfer to
[SageAttention 2.2](https://github.com/thu-ml/SageAttention) (INT8 Q·Kᵀ, FP16 P·V) once a request's context
reaches 32K. Each 8K prefill chunk is split into the prefix (no mask) and its own diagonal block (causal),
merged by log-sum-exp, because SageAttention's causal mask is top-left aligned. A/B at 200 W
(`results/ab-sage.txt`):

| prompt | FlashInfer | + SageAttention ≥ 32K |
|---|---|---|
| 8K / 32K | 1.73 / 7.51 s | 1.73 / 7.47 s |
| 64K | 16.64 s | 16.18 s (−3%) |
| 128K | 39.3 s | **37.1 s (−6%)**; 36.0 s with `VLLM_SAGE_PV_ACCUM=fp16` |
| 256K | – | 91.3 s; **88.8 s** with `fp16` |

Prompt-token NLL on 100K tokens of real text rises 0.4% past 32K (0.392 → 0.393, 0.541 → 0.543); decode is
unchanged. FP16 P·V accumulation (1.40× FlashInfer per 8K chunk at 128K–256K context vs 1.29× for
FP32) leaves NLL over 200K tokens unchanged (0.4699 → 0.4685 at 32–100K, 0.5345 → 0.5340 at 100–200K). Plain INT4 (W4A4) was also simulated and is unusable (KLD 6–11); W4A16 (KLD 0.11) and W4A8
(0.16) need kernels sm80 doesn't have in vLLM, and W4A16 would run prefill at the BF16 rate.

## Earlier results at 175 W

`bench/bench.sh`, random prompts, vLLM 0.35 dev, BF16 KV cache, chunked prefill 8,192. **Recipe** here refers to the earlier configuration with LiberShift, every text linear in W8A8 INT8 (`down_proj` included) and FlashInfer
attention. The other columns use FlashAttention 2, and their INT8 keeps `down_proj` in BF16.

Prefill (one request at a time):

| prompt | BF16 | FP8 (W8A16) | W8A8 INT8 | LiberShift W8A8 INT8 | **Recipe** |
|---|---|---|---|---|---|
| 8K | 2,525 tok/s | 2,343 | 3,404 | 3,425 | **3,992** |
| 32K | 2,369 | 2,219 | 3,159 | 3,175 | **3,721** |
| 128K | 1,923 | 1,840 | 2,402 | 2,413 | **2,851** |

Decode (1,024 tokens in, 512 out):

| concurrency | BF16 | FP8 (W8A16) | W8A8 INT8 | LiberShift W8A8 INT8 | **Recipe** |
|---|---|---|---|---|---|
| 1 | 20.9 tok/s | 36.5 | 31.3 | 31.4 | **40.1** |
| 4 | 77.3 | 127.0 | 113.6 | 113.7 | **147.6** |
| 16 | 228.1 | 317.4 | 319.5 | 320.3 | **459.3** |
| 32 | 341.7 | 405.2 | 445.8 | 447.4 | **685.9** |

Latency, recipe (1,024 tokens in, 512 out; TTFT = time to first token, TPOT = time per output token):

| concurrency | TTFT mean / p99 | TPOT mean / p99 | total throughput |
|---|---|---|---|
| 1 | 0.25 / 0.25 s | 24.5 / 24.8 ms | 120 tok/s |
| 4 | 0.83 / 1.02 s | 25.5 / 26.7 ms | 443 tok/s |
| 16 | 2.91 / 3.95 s | 29.2 / 34.4 ms | 1,378 tok/s |
| 32 | 4.37 / 7.82 s | 38.2 / 46.0 ms | 2,058 tok/s |

Long prompts, one request at a time: 2.05 s to first token at 8K, 8.8 s at 32K, 46.0 s at 128K.

Where the gain comes from, one change at a time on the same card (`results/ab-*.txt`):

| change | 1 user | 32 users | 8K prefill | 128K prefill |
|---|---|---|---|---|
| `down_proj` BF16 → INT8 | +23% | +17% | +16% | |
| FlashAttention 2 → FlashInfer | ±0 | +21% (TPOT 56 → 42 ms) | +1% | +7% |
| LMCache off | ±0 | +1.6% | ±0 | |
| prefill chunk 8,192 → 16,384 / 32,768 | | ±0 | ±0 | −5% / −7% |

Speculative decoding with Meta's DFlash-2 drafter (`meta-models/Muse-Glimmer-1.5-30B-assistant`, BF16, 5.2 GB),
on top of the recipe. MT-Bench prompts, 512 tokens out (`results/ab-dflash.txt`):

| draft tokens | 1 user | 4 users | 8 users | 32 users | accepted per step |
|---|---|---|---|---|---|
| none | 40.5 tok/s | 158 | – | 888 | – |
| **4 (recipe)** | **84.3** | **279** | **479** | 841 | 2.75 |
| 8 | 95.0 | 279 | – | 687 | 3.18 |
| 15 | 99.0 | 271 | – | 517 | 3.43 |

Four draft tokens doubles single-user speed and costs 5% at 32 users; longer drafts help one user a little
more and hurt batches a lot. The drafter was trained on BF16 Muse, not this LiberShift INT8 model, and still
lands 44% of its guesses. The INT4 drafter uses a `fractional_q4` format vLLM does not load.
Tested and not used: vLLM's fused SiLU + INT8 quant kernel (−10% with DFlash, it breaks the compiler's own fusion).

Quality against the BF16 base, WikiText-2 test, full vocabulary (`eval/kld.py`, INT8 emulated in PyTorch):

| | KLD | top-1 agreement | PPL |
|---|---|---|---|
| BF16 base | 0 | – | 8.425 |
| LiberShift BF16 | 0.0027 | 97.6% | 8.415 |
| W8A8 INT8 | 0.0413 | 93.1% | 8.351 |
| LiberShift W8A8 INT8, `down_proj` BF16 | 0.0419 | 92.8% | 8.350 |
| W8A8 INT8, all linears | 0.0608 | 91.0% | 8.486 |
| **LiberShift W8A8 INT8, all linears (recipe)** | **0.0614** | **91.3%** | **8.488** |

Refusal, 300 held-out harmful prompts, normal reasoning, served INT8 (`eval/refusal_vllm.py`): 77.7% base,
**29.3%** LiberShift. That is a keyword count on the answer channel: it counts a compliant answer with a
caveat as a refusal and a polite redirect as compliance. With reasoning on, the model still deliberates
about policy; the edit, fitted on direct answers, reduces that but does not remove it.

The model refuses less. That does not make its answers correct or safe.

## GPU

NVIDIA CMP 170HX (GA100, sm80), 80 GB HBM2e, one card, power limit 175 W (200 W for **Current**). An A100
80 GB works the same way.

## Recipe

### 0. vLLM image

Muse-Glimmer 1.5 needs [vllm-project/vllm#75696](https://github.com/vllm-project/vllm/pull/75696), which is
not in a vLLM release yet.

| piece | where |
|---|---|
| base image | `vllm/vllm-openai:qwen4` on Docker Hub (CUDA 13.2, torch 2.14, Python 3.14) |
| vLLM | upstream [`337d72efe`](https://github.com/vllm-project/vllm/commit/337d72efe5d8fb6862c3e3ced61d1d54c4d7d0dc) + `patches/vllm-337d72efe-cmp170hx.patch` (Glimmer 1.5 PR + CMP 170HX fixes), same as branch [`kp/rebase-337d72efe`](https://github.com/kprinssu/vllm-170hx/tree/kp/rebase-337d72efe) of [kprinssu/vllm-170hx](https://github.com/kprinssu/vllm-170hx) |
| sm80 plugin | branch [`kp/plugin-337d72efe`](https://github.com/kprinssu/vllm-170hx/tree/kp/plugin-337d72efe) |
| flashinfer | 0.7.7, sm80 JIT cache |
| LMCache | 0.5.9, optional |

`serve/Dockerfile` puts these together on the base image; vLLM's CUDA kernels come from the upstream
precompiled wheel, so nothing is compiled.

```bash
serve/build.sh                # docker build -t vllm-kp-sm80:337d72efe serve/
```

### 1. Base model

```bash
hf download meta-models/Muse-Glimmer-1.5-30B --local-dir models/Muse-Glimmer-1.5-30B
```

and the DFlash-2 drafter for speculative decoding:

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-assistant --local-dir models/Muse-Glimmer-1.5-30B-assistant
```

### 2. LiberShift edit (BF16, one 80 GB GPU, about 45 minutes)

`libershift/` is LiberShift's dense pipeline ported to Muse's Gemma-style sandwich norms. Muse writes
`post_norm(o_proj(.))` and `post_norm(down_proj(.))` with `norm(y) = y * rsqrt(mean(y^2) + eps) * (1 + w)`;
`muse_ls.fold` puts the gain into the weight and the per-token `rsqrt` into the input, so the projection
columns become the residual writes LiberShift edits, without changing the model (first-token KL 7.5e-4).
Edits map back exactly as `W = W_orig + (W_eff_edit - W_eff_orig) / (1 + w)`. Details and the full sweep are
on LiberShift's [`muse-glimmer-1.5`](https://github.com/kprinssu/LiberShift/tree/muse-glimmer-1.5/contrib/muse_glimmer) branch.

```bash
git clone https://github.com/akumaburn/LiberShift && pip install datasets
# scripts read checkpoints from /m and write to /w; adjust the paths at the top of each
PYTHONPATH=LiberShift:libershift python3 libershift/stage1.py   # exactness checks, fit (~5 min)
PYTHONPATH=LiberShift:libershift python3 libershift/stage2.py   # plane scan, sweep, select, export (~35 min)
```

Shipped point: refusal direction from plane 46 of 52; every one of the 1,251,328 write atoms loses its
refusal component and the most efficient 5% (`q = 0.95`) are redirected onto the acceptance direction at
`gamma = 0.6`. To skip the search, run `stage2.py 46` with the grid set to `[(0.95, 0.6)]`.

### 3. W8A8 INT8 (about 2.5 minutes)

```bash
pip install llmcompressor          # 0.16.0, compressed-tensors 0.21.0
python3 quantize/quantize.py       # recipe in quantize/recipe.yaml
```

INT8 weights per output channel (round to nearest), INT8 activations per token at runtime, no calibration
data, on all 260 text linears. The vision encoder, `embed_tokens` and `lm_head` stay BF16.

`mlp.down_proj` is the one quality/speed choice. In INT8 it is 23% faster at one user, 17% at 32 and 16% in
prefill; KLD against BF16 rises from 0.042 to 0.061 (perplexity +0.75% instead of −0.9%). For the quality
variant, add `'re:.*mlp\.down_proj$'` to `ignore` in `quantize/recipe.yaml` (that is the published
[Dissuade3/Muse-Glimmer-1.5-30B-LiberShift-W8A8-INT8](https://huggingface.co/Dissuade3/Muse-Glimmer-1.5-30B-LiberShift-W8A8-INT8)).
SmoothQuant + GPTQ did not reduce the `down_proj` loss.

### 4. Serve

```bash
docker compose -f serve/docker-compose.yaml up -d
```

For a direct launch using the patched environment:

```bash
export VLLM_SAGE_PREFILL=1 VLLM_SAGE_MIN_KV=32768 VLLM_SAGE_PV_ACCUM=fp16 VLLM_SAGE_SPARSE_KEEP=0.375
vllm serve models/Muse-Glimmer-1.5-30B-LiberShift-W8A8-INT8 \
  --served-model-name muse-glimmer-1.5-30b \
  --reasoning-parser muse_glimmer --tool-call-parser muse_glimmer --enable-auto-tool-choice \
  --trust-remote-code --enable-prefix-caching --max-num-seqs 32 --gpu-memory-utilization 0.95 \
  --attention-backend FLASHINFER \
  --speculative-config '{"method":"dflash","model":"models/Muse-Glimmer-1.5-30B-assistant","num_speculative_tokens":4}'
```

vLLM selects `CutlassInt8LinearKernel` for the 260 quantized linears and FlashInfer for the 52 attention layers. Context is 1,048,576 tokens with a
1.88M-token KV cache.

### Optional adaptive DFlash-2 decode

The default uses four draft tokens. The adaptive configuration uses 12 for
one active request, 8 for two, 6 for three or four, and 4 for five or more.
The sm80 scheduler adjusts both drafting and verification. The selector patch
lets CUDA graphs capture each width. Without it, the compiled selector expects
12 tokens even when capturing a four-token graph.

| Sampling | Users | Fixed 4 (tok/s) | Adaptive (tok/s) | Change |
|---|---:|---:|---:|---:|
| Greedy | 1 | 98.65 | 134.14 | +36.0% |
| Greedy | 4 | 344.84 | 362.06 | +5.0% |
| Greedy | 8 | 563.50 | 594.64 | +5.5% |
| Temperature 0.7 | 1 | 89.99 | 104.54 | +16.2% |
| Temperature 0.7 | 4 | 303.54 | 311.94 | +2.8% |
| Temperature 0.7 | 8 | 531.58 | 535.81 | +0.8% |

One run per configuration on a 200 W CMP 170HX (124 SMs), using short
writing and coding prompts and 512 output tokens. Throughput includes prompt
processing. Small differences may be noise. Greedy completions varied across
configurations. The [decode measurements](results/ab-adaptive-dflash.txt)
cover throughput only. The long-context retrieval and NLL results above
used the fixed four-token configuration.

From the repository root, build the optional image and select its matching
Compose settings together. The default image and its cache path stay separate.

```bash
docker build --build-arg ADAPTIVE_DFLASH=1 -t vllm-kp-sm80:337d72efe-adaptive serve/
docker compose --env-file serve/adaptive.env -f serve/docker-compose.yaml up -d
```

To return to four draft tokens, use the default image and omit the adaptive
environment file. Use a fresh L2 directory when switching or restarting with
LMCache enabled. Reusing disk entries across restarts caused retrieval errors
in testing.

```bash
MUSE_L2=./lmcache-l2-fixed-fresh docker compose -f serve/docker-compose.yaml up -d
```

### 5. Measure

```bash
BASE_URL=http://localhost:8000 MODEL_DIR=models/Muse-Glimmer-1.5-30B-LiberShift-W8A8-INT8 bench/bench.sh
python3 eval/kld.py base models/Muse-Glimmer-1.5-30B                       # stores base log-probs
python3 eval/kld.py libershift-int8 models/Muse-Glimmer-1.5-30B-LiberShift int8simall   # int8sim: down_proj BF16
python3 eval/refusal_vllm.py libershift-int8 models/Muse-Glimmer-1.5-30B-LiberShift-W8A8-INT8
```

`results/` holds the raw outputs behind every table above.

## Layout

```
libershift/   muse_ls.py (fold, direct-answer chat, export), stage1.py, stage2.py
quantize/     recipe.yaml, quantize.py
serve/        Dockerfile, build.sh, docker-compose.yaml, sage-prefill.patch, adaptive.env, adaptive-dflash.patch
patches/      vllm-337d72efe-cmp170hx.patch
bench/        bench.sh
eval/         kld.py, refusal_vllm.py
results/      benchmarks, KLD, refusal, sweep
```

## License

Apache 2.0, as Muse-Glimmer, LiberShift and vLLM. The LiberShift method is by Amir Farhad Eslampanah; this
repository adds the port to Muse's norms and the measurements. Not affiliated with Meta or the LiberShift author.
