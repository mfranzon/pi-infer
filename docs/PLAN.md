# Plan

Written 2026-11-29, after milestone 4. Numbers marked *estimate* are arithmetic to be replaced by measurements.

## Where we are

| Milestone | State | Evidence |
|---|---|---|
| 1. Skeleton | ✅ | `make test` 20/20 on Mac (clang) and Pi 5 (GCC 14) |
| 2. `.pim` model file | ✅ | format v2: tensors + HF text files (tokenizer, chat template) in one mmap'd file |
| 3. Tokenizer | ✅ | 3069 texts identical to HF `tokenizers`; 16 MB/s on a Pi |
| 4. f32 reference | ✅ | logits within 3e-4 of HF transformers f32, greedy identical, on Mac and Pi |

The reference runs at ~0.8 tok/s on one Pi. It stays as the yardstick every fast kernel is checked against.

## What to beat

pi-engine (distributed-llama fork), LFM3-1.7B q40, `pi/bench.sh` (~340-token prompt, then ~260 tokens):

| Nodes | Prefill tok/s | Decode tok/s |
|---|---|---|
| 1 | 11.0 | 9.6 |
| 2 | 20.7 | 16.6 |

*Estimate:* q40 is ~4.5 bits per weight, so ~1 GB of weights is read per decoded token. At 9.6 tok/s that is
~9.5 GB/s, likely close to what a Pi 5's LPDDR4X delivers. If so, **decode is memory-bound and only fewer bytes
per token make it faster**, while **prefill is far from the compute limit** (4 × A76 at 2.4 GHz with `sdot` is
in the hundreds of GMAC/s; a token is ~1.7 GMAC). Step 5.0 checks this before anything is optimised.

## Milestone 5: fast kernels on one Pi

Every step ends with the model-level check against the reference, on a Pi.

**5.0 Measure the roofline.** A `pim-bench` tool: read bandwidth with 1–4 threads over buffers larger than the
2 MB L3, `sdot` throughput per core, thread wake-up latency. Outcome: the ms/token floor for each weight format,
and the decode and prefill targets for the rest of the milestone.

**5.1 Quantized weights in `.pim`.** `pim-convert --quant q4|q8`: blocks of 32 with an f16 scale, rows repacked
for `sdot` (several rows interleaved so one load feeds several dot products). Matrices only; norms, conv
kernels and the small gate projection stay f32. Decide the embedding / tied head separately: it is 15% of the
weights and is read whole every token.
Quality gate (`pim-reference`-style tool): KL divergence and top-1 agreement vs the f32 reference on the
fixture prompts, plus perplexity on a fixed text. Compare q4 against dllama's q40 at the same positions.

**5.2 Thread pool.** Four persistent workers pinned to the cores, a spin-then-sleep barrier, static row
partitioning. Wake-up cost matters: a token is ~170 matrix products.

**5.3 Decode kernels.** Activations quantized to int8 once per product; `sdot` q4×q8 and q8×q8 matvec; fused
products that share an input (w1+w3; q+k+v+gate; in_proj). Target: within ~10% of the 5.0 bandwidth floor.

**5.4 Attention and convolution state.** KV cache in f16; the six sliding layers keep a 256-entry ring, the six
full layers grow. Conv state is 6 × 2048 per conv layer. Budget the KV memory against the 4 GB (with ~1 GB of q4
weights, a long context is affordable; work out the number).

**5.5 Prefill.** Batched products (a tile of tokens per weight block), where the work is compute-bound. Chunked
prompts. Target: well above dllama's 11 tok/s.

**5.6 Engine API.** `prefill(tokens)` / `decode(token) -> logits` over the fast kernels, with the reference
check, kernel unit tests, and a benchmark that runs `pi/prompt.txt` like `bench.sh` so numbers compare directly.

Exit: on one Pi, decode and prefill both beat dllama's 9.6 / 11.0 tok/s at equal or better quality than q40.

## Milestone 6: usable

- Sampling: temperature, top-k, top-p, repetition penalty, defaults from `generation_config.json`; seeded.
- Chat formatting: render LFM3's ChatML (system / user / assistant, thinking on or off) from the embedded
  `chat_template.jinja` behaviour, checked against HF `apply_chat_template` output. Tools later.
- CLI chat, then an HTTP API compatible with what Local Office already speaks to dllama-api (chat
  completions, streaming). One request at a time first.

## Milestone 7: several Pis

Designed from measurements, not from dllama's choices:

1. Measure the links: ping-pong latency and throughput for 4–16 KB messages over TCP (NODELAY) and UDP
   between Pis on the switch.
2. Model it: tensor parallel needs two all-reduces of a 2048-vector per layer, 48 per token; with 4 KV heads it
   splits over 1, 2 or 4 nodes. Decode is bandwidth-bound, so splitting the bytes should scale if the 48 syncs
   stay cheap. Prefill can amortise one sync over many tokens.
3. Build the smallest version that the model says wins, measure, iterate.

Constraint: pi1 browns out under load on its shared charger; plan for 3 nodes until it has its own supply.

## Open questions

- Is the Pi really at its bandwidth ceiling at 9.6 tok/s (5.0 answers it)? If so, decode gains come only from
  bytes: 4-bit everywhere, a cheaper head, or speculative decoding later.
- q4 vs q40 quality: does block size or an int8 head make a measurable difference on this model?
- Chat template: a small Jinja subset, or LFM3's format written by hand and verified against HF?
