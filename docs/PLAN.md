# Plan

Written 2026-11-29, after milestone 4. Numbers marked *estimate* are arithmetic to be replaced by measurements.

## Where we are

| Milestone | State | Evidence |
|---|---|---|
| 1. Skeleton | ✅ | `make test` 20/20 on Mac (clang) and Pi 5 (GCC 14) |
| 2. `.pim` model file | ✅ | format v2: tensors + HF text files (tokenizer, chat template) in one mmap'd file |
| 3. Tokenizer | ✅ | 3069 texts identical to HF `tokenizers`; 16 MB/s on a Pi |
| 4. f32 reference | ✅ | logits within 3e-4 of HF transformers f32, greedy identical, on Mac and Pi |

The reference runs at ~1 tok/s on one Pi. It stays as the yardstick every fast kernel is checked against.

## What to beat

pi-engine (distributed-llama fork), LFM3-1.7B q40, `pi/bench.sh` (~340-token prompt, then ~260 tokens):

| Nodes | Prefill tok/s | Decode tok/s |
|---|---|---|
| 1 | 11.0 | 9.6 |
| 2 | 20.7 | 16.6 |

q40 is ~4.5 bits per weight, so ~1 GB of weights is read per decoded token; at 9.6 tok/s dllama streams
~9.3 GB/s. Step 5.0 measured what the Pi can do.

## Measured limits (step 5.0, `pim-bench` on pi4)

Pi 5, 4 × Cortex-A76 at 2.4 GHz, 16 KB pages, `asimddp` (sdot) but no i8mm; 512 MB buffer, best of 5 passes.

| Threads | read GB/s | q8 dot GB/s | q4 dot GB/s | sdot GMAC/s |
|---|---|---|---|---|
| 1 | 14.0 | 14.0 | 10.0 | 77 |
| 2 | 13.2 | 13.5 | 13.4 | 153 |
| 3 | 12.7 | 12.7 | 12.8 | 230 |
| 4 | 12.1 | 11.9 | 12.0 | 264 |

- **One core saturates the memory.** More threads *lower* bandwidth slightly (14.0 → 12.1 GB/s), whether
  each thread streams one big slice or every 2–16 MB matrix is split four ways. Decode threads exist to
  hide compute, not to add bandwidth: q4 needs 2 threads (one core unpacking nibbles tops out at 10 GB/s).
- sdot runs at the A76's peak, 32 MACs per cycle per core (2 pipes × 16).
- Waking 3 workers and waiting for them: 0.44 µs spinning, 6.9 µs on a condition variable. At ~170
  products per token that is 0.07 ms vs 1.2 ms: spin between products, sleep only between tokens.

The 143 matrices hold 1.728 G weights (the tied head alone is 0.262 G, 15%), all read every decoded token:

| Format | GB/token | Floor ms/token | Ceiling tok/s |
|---|---|---|---|
| bf16 | 3.46 | 247 | 4.0 |
| q8 (34 B / 32) | 1.84 | 132 | 7.6 |
| q4 (18 B / 32) | 0.97 | 73 | 13.8 |

Consequences:
- **Decode is memory-bound.** dllama's 9.6 tok/s is 70% of the q4 ceiling. Within 10% of the floor
  means **~12.5 tok/s with q4**; q8 everywhere cannot beat dllama at all. Going past 13.8 takes fewer bytes:
  a q4 head is 11 ms of the 73, a smaller head format or fewer weights (speculative decoding) later.
- **Prefill is compute-bound with huge headroom**: ~1.7 GMAC per token against 264 GMAC/s is ~6.5 ms, a
  ceiling of ~150 tok/s before unpacking and attention costs (dllama: 11). Target: 60+ tok/s.

## Milestone 5: fast kernels on one Pi

Every step ends with the model-level check against the reference, on a Pi.

**5.0 Measure the roofline.** ✅ `pim-bench`: read bandwidth with 1–4 threads over buffers larger than the
2 MB L3, `sdot` throughput per core, thread wake-up latency. Results and targets above.

**5.1 Quantized weights in `.pim`.** ✅ `pim-convert --dtype q4|q8 [--head <dtype>]`: blocks of 32 with an
f16 scale, four rows interleaved per 16-byte load (`src/quant.hpp`). Matrices only; norms, conv kernels and the
small gate projection stay f32. q4 scales are fitted per block (least squared error over a few candidates
around q4_0's max-abs scale); `--q4-scale maxabs` gives q4_0's scales, which are dllama's q40 weights.
Quality (`pim-quality`, weights only: the reference forward pass on dequantized weights, against bf16;
`tests/data/bench-prompt.txt` as raw text, and as a chat whose 256-token answer comes from the reference):

| Format | GB | text KL | text top-1 | text ppl | chat KL | chat top-1 |
|---|---|---|---|---|---|---|
| bf16 | 3.46 | 0 | 100% | 13.33 | 0 | 100% |
| q8 | 1.84 | 0.0004 | 98.0% | 13.30 | 0.0008 | 99.2% |
| q4, q8 head | 1.11 | 0.112 | 87.7% | 14.74 | 0.198 | 82.6% |
| **q4** | 0.98 | 0.125 | 86.2% | 14.81 | 0.206 | 81.7% |
| q4, q4_0 scales (= q40) | 0.98 | 0.127 | 86.2% | 14.54 | 0.216 | 81.5% |

- q8 is practically lossless; q4 is not: ~0.2 nats of KL and 1 token in 5 differs from bf16 on the chat.
- Fitted scales beat q4_0's by ~4% in KL at no runtime cost, so q4 is at least as good as dllama's q40
  weights (dllama also quantizes activations to q8; ours will too, measured in 5.3).
- A q8 head buys ~5% of KL for 0.13 GB more per token (+9 ms, ~12%): **the head stays q4.**
- Making q4 better at the same bytes is open (see below), not needed to beat dllama.

**5.2 Thread pool.** ✅ `src/thread_pool.hpp`: persistent workers pinned to cores 1..n-1 (the caller is thread
0), `run(fn)` / `parallelFor(n, align, fn)` with static contiguous ranges. Workers spin for 1 ms after a step
and then sleep on `std::atomic::wait` (a futex), so the steps of a token find them awake. On pi4, an empty
step with 4 threads takes 0.33 µs with the workers spinning and 4.4 µs to wake them (`pim-bench`): ~0.06 ms
per token. The f32 reference uses it too: still within 3e-4 of HF on pi4, now 1.07 tok/s (was ~0.8). No TSan on either machine (see the tests' stress loops instead).

**5.3 Decode kernels.** ✅ `src/kernels.hpp`: activations quantized to int8 (blocks of 32, f32 scale) once per
input; q4×q8 and q8×q8 matvec with `sdot` by lane over the 4-row groups (q4: unsigned nibbles, minus 8 × the
block's activation sum). All 143 matrices of a token on pi4 (`pim-bench --model ...-q4.pim`):

| Threads | ms/token | GB/s | vs the 71.4 ms floor |
|---|---|---|---|
| 1 | 126.3 | 7.7 | compute-bound |
| 2 | 83.9 | 11.6 | +18% |
| **3** | **78.6** | **12.4** | **+10%** |
| 4 | 82.7 | 11.8 | +16% |

- int8 activations cost almost nothing (`pim-quality` with `kernels:` candidates, KL vs bf16): q4 0.1252 →
  0.1265 on the text and 0.2063 → 0.2086 on the chat; q8 0.0008 → 0.0022 on the chat.
- **Decode runs on 3 threads**: a 4th adds contention, not bandwidth (as in 5.0).
- Fusing products into one parallel step gains <1% (81.6 vs 82.3 ms with 4 threads): the pool's wake-up is
  too cheap to matter, so products stay separate.
- One core does 7.7 GB/s of q4 against 10 for 5.0's synthetic loop; two blocks per iteration gained 4%.
  More would let 2 threads reach the bandwidth limit, not needed for now.
- The reference with `useKernels` (kernel products, everything else still the slow f32 reference) generates
  **10.0 tok/s on pi4** over a 256-token answer: already past dllama's 9.6. The other ~17 ms per token
  are attention, norms and allocations in reference code, which 5.4 and 5.6 replace.

**5.4 Attention and convolution state.** ✅ `src/lfm3_engine.hpp`: the fast single-token forward pass. KV
cache in f16: the 6 full layers one slot per position up to `maxContext`, the 5 sliding layers a 256-slot ring
(position p in slot p % 256, exactly their window). Conv state is a 6-row ring per conv layer. Buffers are
allocated once; the KV cache is reserved but only touched as the sequence grows.

- **Memory:** 12 KB per position (6 full layers × K and V × 512 × f16) plus 2.5 MB of sliding rings: 384 MB
  at the default 32K context, which fits next to ~1 GB of q4 weights in 4 GB. LFM3's full 262K would need 3 GB.
- **Correct:** against the exact q4 reference (dequantized weights, double), the engine's KL is 0.00078 on the
  text (the reference with the same kernels: 0.00081) and 0.0032 on the 605-token chat (0.0023), past the
  sliding window. Engine vs kernel reference differs by ~0.001–0.004: different samples of the int8 rounding
  noise (f32 vs double norms move values across rounding boundaries), not f16 KV (rounding the reference's KV
  to f16 changed nothing).
- **Speed on pi4** (`pim-run`, bench prompt as a chat, 3 threads): **decode 11.6 tok/s** (dllama 9.6, +21%);
  prompt 13.8 tok/s fed one token at a time (dllama 11.0). 4 threads: 11.0. Context length barely matters
  yet (11.7 tok/s at 270 positions, 11.6 at 600).
- **Where the 86 ms go** (timers, 128-token answer): products 80.3, SiLU 1.6, activation quantization 0.3,
  attention 0.5, the rest 0.7. Spreading SiLU over the pool did not move the end-to-end number. Decode is
  now the products: 80 ms against the 71.4 ms floor.

**5.5 Prefill.** ✅ Batched products in `src/kernels.hpp` (`matmul`), the engine's forward pass over a batch
of tokens (`Lfm3Engine::prefill`, `evaluate`), and `pim-run` prefilling the prompt in batches of 64 on 4 threads.
- **Kernel**: a 4-row weight block is unpacked once (q4 nibbles to int8, 3 instructions per 16 bytes with the
  ×16 trick) and multiplied with a tile of 8 token vectors while it sits in registers. Loops are blocked so a
  ~128 KB chunk of weights stays in L2 while every tile sweeps it; without that, 4 threads at 64 tokens lost a
  third of their speed to activations spilling out of L2. 39 GMAC/s per core (A76 sdot peak 77): each
  token-block takes 8 sdots plus ~5 more vector instructions (zeroing, convert, two scale multiplies, unpack),
  and both pipes are busy; the per-block scales of the format set that floor. Tried and dropped: two sdot
  chains per token, tiles of 4 or 6, an activation layout interleaved per tile, compiler barriers.
- **Products over the whole model** (`pim-bench --products`, all matrices but the head): 9.7–10 ms per prompt
  token with 4 threads (~150 GMAC/s, ~100 tok/s ceiling), 12.7 with 3, 38 with 1.
- **Engine**: one forward pass for 1..batch tokens; decode is the batch of one through the matvec kernels on 3
  threads, prefill batches through matmul on 4. A batch writes all its keys before attending, so the sliding
  layers' ring holds window + batch - 1 slots. Batching is checked on a tiny random model
  (`tests/test_lfm3_engine.cpp`: evaluate / prefill vs decode, the window crossed inside batches; shrinking the
  ring back to `window` fails it) and on the real one with `pim-quality prefill:` (below).
- **Speed** (bench prompt as a chat, 348 tokens): **prefill 85 tok/s on pi2** (dllama 11.0, ×7.7), decode
  11.7 tok/s. Prefill time: products 86%, attention 7%, SiLU 3%, activation quantization 2%. Batches of 32,
  64 and 128 are within 2%.
- **pi4 cannot hold 4 cores of sdot**: its supply sags (`get_throttled` 0x50005, under-voltage and throttling
  *now*, in 20% of samples) and prefill drops to 66 tok/s, the same as 3 threads; with 2 or 3 threads it never
  throttles. pi2 (0x0 since boot) runs at full speed. The firmware's clock reading still says 2.4 GHz.
- **Quality** (pi4, `pim-quality` against exact q4): batched prefill is as close as decode token by token.
  Text: KL 0.00081 (decode 0.00078), top-1 97.7% for both. Chat (605 tokens, the window crossed inside
  batches): 0.0025 (decode 0.0024), top-1 98.7% / 98.5%. The same int8 rounding noise either way.

**5.6 Engine API and benchmark.** ✅ The API landed with 5.5: `Lfm3Engine::prefill(tokens)` (batches),
`decode(token) -> logits`, `evaluate(tokens)` (logits at every position, for scoring), `reset()`. Checks:
kernel unit tests (`tests/test_kernels.cpp`), the tiny-model engine test, and `pim-quality engine:` /
`prefill:` against the reference. `tools/bench.sh [host]` runs dllama's benchmark the same way
(`pim-run --steps 600`: raw prompt, 600 positions, no stop at end of turn, dllama's summary format):

| pi2, LFM3-1.7B | Prompt (Evaluation) tok/s | Generation (Prediction) tok/s |
|---|---|---|
| dllama, q40, 4 threads | 10.96 | 9.58 |
| **pi-infer, q4, 4 / 3 threads** | **85.2** | **11.61** |

The prompt is 340 tokens here and 339 in dllama's run (not investigated: one token of tokenization).

Exit: on one Pi, decode and prefill both beat dllama's 9.6 / 11.0 tok/s at equal or better quality than q40.
✅ **Met**: 11.6 / 85 tok/s (+21%, ×7.8). Weights: fitted q4 scales are ~4% better in KL than q40's (5.1);
activations: int8 per block of 32, as dllama's q80, adding ~0.002 nats on the chat (5.3–5.5).

## Milestone 6: usable

**6.1 Sampling.** ✅ `src/sampler.hpp`: HF generate()'s processors in its order: repetition penalty over every
token so far (prompt included; a seen token's logit divided by it, multiplied if negative), temperature, top-k
(keeping every tie of the k-th, as HF does), top-p, then a draw from a seeded splitmix64, so a seed gives the
same text on every machine. Defaults from the embedded `generation_config.json` (LFM3: temperature 0.1,
top-k 50, repetition penalty 1.1), stop at its `eos_token_id`; `pim-run --greedy | --temperature | --top-k |
--top-p | --repetition-penalty | --seed`, the seed printed after every run.
- Checked against transformers' own logits processors (`tests/data/sampler.json`, `tools/gen-sampler-fixtures.py`):
  18 cases over 6 settings, the same surviving tokens and probabilities within 1e-5. Which tokens of an exact
  tie at the top-p boundary survive is unspecified in HF (torch's sort); the fixtures avoid such ties there.
- Cost per token on pi2 (decode 11.6 tok/s greedy): LFM3's defaults ~0 (top-k by a one-pass heap); top-p over
  the full vocabulary ~2% (tokens at or below (1 − top_p) / n are a tail HF drops anyway, so only the rest
  is sorted). A full sort of the 128K logits had cost 14%.

**6.2 Chat formatting.** ✅ `src/chat.hpp`: LFM3's chat format written out by hand from `chat_template.jinja`
(no Jinja engine), for system / user / assistant turns with thinking on or off. 84 renderings (21
conversations × generation prompt with thinking on / off, none, preserved thinking) are identical to HF
`apply_chat_template` (`tests/data/lfm3-chat.json`, `tools/gen-chat-fixtures.py`, which loads the tokenizer
from its files so no model code runs). What the template does that matters later:
- The generation prompt ends in `<think>` (thinking on) or `<think></think>` (off).
- Assistant turns before the last user turn are rendered `<think></think>` + the answer (the text after any
  `</think>`, trimmed): a conversation's earlier thinking is dropped, so the text the model generated is not
  the text it is later shown. 6.3 has to re-prefill from where they differ, not just append.
- `parseAssistantReply` splits a reply as the tokenizer config's response template does
  (`<think>\n?` … `</think>\s*`).
- Images and video throw. (Tools and tool turns: 6.5.) `isKnownChatTemplate` checks the embedded template byte
  for byte (FNV-1a); `pim-run --chat [--system T] [--no-think]` warns if it differs.
- `pim-quality --chat` keeps its own fixed wrapping (no `<think>`), so its numbers stay comparable.

**6.3 CLI chat.** ✅ `pim-chat <model.pim> [--system T] [--no-think] [--hide-thinking] [--max-tokens N]` plus
the generation flags shared with `pim-run` (`src/cli.hpp`). Replies stream as they are generated, the thinking
dimmed on a terminal; Ctrl-C stops a reply (it stays in the conversation), `/reset`, `/think`, `/quit`; a line
ending in `\` continues.
- `src/chat_session.hpp` (`ChatSession`): takes the whole conversation each turn, as an HTTP API receives it,
  renders and tokenizes it, and prefills only what the engine does not already have. The engine is
  checkpointed at the end of every prompt (`Lfm3Engine::checkpoint / restore`: the conv layers' last inputs
  and the sliding rings, ~4 MB; full-attention entries before the position are never overwritten): when the
  new rendering keeps the engine's sequence it appends, when it differs inside the last reply (thinking
  dropped, an answer the template trims) it goes back to the checkpoint, otherwise it starts over.
- Streams UTF-8 whole (a character split across tokens is held back), separates thinking from the answer at
  the `</think>` token, and drops the newline after `<think>` and the whitespace after `</think>`, as the
  response template does. Ends at an end token, `--max-tokens`, or a full context.
- Checks: the tiny-model test restores a checkpoint after the window and the ring were overwritten and gets
  logits identical to a fresh run; scripted conversations on the Mac and pi2 (11.6–12 tok/s): with thinking
  off a turn reuses everything before it; with thinking on, everything up to the previous reply.

**6.4 HTTP API.** ✅ `pim-serve <model.pim> [--host A] [--port N] [--api-key K] [--think-inline]`: OpenAI chat
completions over a small HTTP/1.1 server of our own (`src/http.hpp`, POSIX sockets, one request at a time,
`Connection: close`), `src/openai_api.hpp` for the protocol. Default 127.0.0.1:9990 (dllama-api's port).
- Routes: `GET /v1/models` (the file name as id, `max_model_len` = the context), `POST /v1/chat/completions`
  (plain, or server-sent events with `stream`, `[DONE]` at the end, usage with `stream_options.include_usage`),
  `GET /health`, CORS preflight. Errors are OpenAI-style JSON with a status (dllama-api drops the connection).
- Read: messages, max_tokens / max_completion_tokens, temperature, top_p, top_k, repetition_penalty, seed
  (absent: the model's defaults). Thinking off by `reasoning_effort: "none"`, `chat_template_kwargs.enable_thinking`
  or a top-level `enable_thinking`. Thinking comes back in `reasoning_content` (as llama-server and vLLM send it;
  `--think-inline` puts it in content as `<think>…</think>`, as dllama-api does).
- `response_format` json_object / json_schema is asked for in words at the end of the last user message (what
  Local Office does for dllama), and enforced since 6.6. Ignored and logged: stop (tools: 6.5). Images are refused
  with 400.
- Requests that extend the conversation reuse the engine's work (`ChatSession`, 6.3); a client that disconnects
  stops its stream. The think tags are not sampled where they cannot belong (`<think>` never, `</think>` only
  while thinking): with thinking off the 1.7B model otherwise sometimes answers twice around a stray `</think>`.
- Local Office (its own `models.external` + `probe`, unmodified) takes it as an OpenAI-compatible server:
  chat, stream, think_off (`reasoning_effort`), json_schema; context 32768. Not vision, not tools. Checked on
  the Mac and on pi2 through an SSH tunnel (Local Office only talks to localhost); 12 tok/s on pi2. Also
  checked with the `openai` Python client: plain, streamed with usage, cached tokens reported on a follow-up turn.

**6.5 Tool calling.** ✅ `tools` in a request are rendered as LFM3's template does (each function's JSON, as
Python's `json.dumps` writes it, in `<tools>` after the system prompt; `defer_loading` tools left out), and so
are assistant `tool_calls` (`<tool_call>\n<function=f>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>`,
arguments that OpenAI sends as JSON text parsed first) and `tool` turns (`<tool_response>`; consecutive results
with the same `tool_call_id` share one, a part per line).
- Replies are parsed as HF `parse_response` does with the tokenizer config's `response_template`
  (`parseAssistantReply`): thinking and content trimmed, each `<tool_call>` region a call, its
  `<parameter=k>` values strings cast by the tool's schema (`integer`, `number`, `boolean`, `null`, `object`,
  `array`, in the order the schema lists them, else the text). As in HF, content around calls keeps only the
  text after the last one.
- `src/json.hpp`: numbers remember whether they were written as integers, and `dumpsPython` writes JSON as
  Python does (`, ` and `: `, `1.0`, `1e-07`, `1e+16`), the template's `tojson`.
- Checked against HF: 68 more renderings (17 tool conversations × 4 option sets: OpenAI-style and bare
  functions, every kind of argument value, merged / list / mapping / empty / pre-wrapped results, Python
  float formatting) and 34 parses (17 replies, with and without the tools' schemas: casts, multi-line values,
  a `</parameter>` inside a value, repeated keys, unknown tools, a call cut off) are identical
  (`tests/data/lfm3-chat.json`).
- `pim-serve`: tool calls come back as `tool_calls` with `call_<hex>` ids and finish reason `tool_calls`;
  content is null when the reply is only calls. Streamed, text passes through at once except what could be
  the start of `<tool_call>` (`ToolCallStream`), and each call is sent complete in one delta with its
  `index`, as Local Office's agent loop accumulates them. `tool_choice: "none"` leaves the tools out;
  `"required"` and named functions are not enforced (logged). OpenAI media parts (`image_url`, `input_audio`,
  `file`) are still refused, as are tool search results (`tool_reference`, `additional_tools`).
- Checked with the `openai` Python client running an agent loop (weather + add tools, call, results,
  answer), plain and streamed, thinking on and off, on the Mac and on pi2: both calls in one turn with typed
  arguments (`"days": 3`, `"a": 17.5`), the same replies streamed and not, 11.7–11.9 tok/s on pi2; the turn
  after the results reuses 202 of 242 prompt tokens (thinking off) and 287 of 326 (on, back to the
  checkpoint). Tests also pass under ASan + UBSan on pi4.

**6.6 JSON replies.** ✅ `response_format` is enforced while sampling. `src/json_grammar.hpp` compiles a JSON
schema (or "any object" for `json_object`) into a byte-level matcher: a pushdown automaton whose stacks fork
where the schema branches (anyOf, type lists, enum values, property names sharing a prefix), so there is no
grammar engine and no per-tokenizer precomputation.
- Enforced: type, enum, const, properties (any order, each once), required, additionalProperties, items,
  min/maxItems, min/maxLength, anyOf / oneOf, allOf of one schema, nullable, local `$ref`, recursion included.
  An object with properties takes no other keys unless additionalProperties allows them. Not enforced
  (logged as ignored): pattern, format, numeric bounds, uniqueItems, prefixItems, not, if/then. Whitespace runs
  are capped at 48 bytes and numbers at 32 bytes, nesting at 32 levels; nothing may follow the value.
- `Sampler::sample(..., allowed)` draws from its usual distribution restricted to allowed tokens: it draws,
  and if the token is refused it drops it and draws again (that gives the same distribution). After 8 refusals
  it checks every candidate, and if none is allowed it masks the whole vocabulary. Greedy gives the best
  allowed token. The usual case checks a token or two. A full-vocabulary pass costs 5–18 ms on the Mac.
- `ChatSession` constrains only the answer: thinking stays free and the matcher starts after `</think>`. Added
  tokens are never allowed, the end token only once the value is whole, and the reply stops as soon as the
  value can go no further (a closed object), without decoding the end token. With `tools` the format is
  only asked for in words, because the reply may be a call.
- Checked with the `openai` client on the Mac and on pi2: json_object, a strict json_schema (enum, an array
  with 2–4 items, required keys), thinking on (1573 tokens of thinking, then the JSON) and off, streamed. A
  prompt that asks for a fenced markdown table and no JSON still yields valid JSON, greedy too, and at
  temperature 1 with top-k 0. On pi2, JSON replies run at 11.7–12.2 tok/s, as fast as without a format. The
  only slow case, 10.1 tok/s, is top-k 0, which sorts the full vocabulary anyway. Tests also pass under ASan
  + UBSan on pi4.

## Milestone 7: several Pis

Designed from measurements, not from dllama's choices. Milestone 9's four-node Qwen4 is the first user of it: the
network layer is `src/net.*` (`Mesh`), the tools `tools/pim-net.cpp` (links) and `tools/pim-qwen4-cluster.cpp`.

**7.1 The links** (measured 2026-12-09 on the gigabit switch; use the 192.168.2.x addresses: the hostnames `pi1..pi4` resolve
to the other network on a Pi). `pim-net ping`, 3000 round trips between pi1 and pi2, TCP with `TCP_NODELAY`:

| message | blocking p50 / p99 (us) | spinning p50 / p99 (us) |
|---|---|---|
| 8 B | 55 / 58 | 48 / 52 |
| 256 B | 60 / 63 | 54 / 55 |
| 1 KB | 89 / 101 | 82 / 83 |
| 2 KB | 153 / 156 | 147 / 153 |
| 8 KB | 261 / 273 | 246 / 250 |
| 16 KB | 423 / 429 | 401 / 406 |
| 32 KB | 671 / 694 | 673 / 680 |
| 40 KB | 849 / 878 | 854 / 866 |

- A round trip costs 55 us at the floor and about 8.3 us per KB each way: past ~8 KB the link, not the latency, is the
  cost (1 Gbit/s is 8 us per KB). Spinning on the socket saves 5-15 us, nothing more.
- UDP (500 round trips, spinning): 1 KB 78 us; 8 KB 237 us as one datagram, 193 us as 1472-byte frames; 16 KB 392 and
  247 us. At best 20% under TCP for 8-16 KB, and a lost datagram needs our own retransmit: not worth it. TCP it is.

**All-reduce of the real vectors** (`pim-net mesh`, one process per Pi, 3000 back-to-back all-reduces of f32; us, mean / worst
p99 over the ranks; *direct* = everyone sends the whole vector to everyone, *rsag* = reduce-scatter then all-gather):

| nodes | floats | direct, blocking | direct, spinning | rsag, blocking | rsag, spinning |
|---|---|---|---|---|---|
| 2 | 256 | 69* / 100 | 43 / 86 | 69 / 84 | 59 / 80 |
| 2 | 2048 (the hidden state) | 123 / 186 | 123 / 192 | 158 / 166 | 149 / 165 |
| 2 | 8192 (4 streams) | 341 / 383 | 335 / 364 | 403 / 428 | 390 / 406 |
| 3 | 2048 | 226 / 293 | 223 / 294 | 216 / 242 | 211 / 237 |
| 3 | 8192 | 721 / 1010 | 722 / 1069 | 566 / 626 | 553 / 608 |
| 4 | 256 | 74 / 96 | 68 / 93 | 106 / 130 | 100 / 122 |
| 4 | **2048** | 303 / 377 | 298 / 360 | **233 / 262** | **226 / 265** |
| 4 | 8192 | 1048 / 1164 | 1040 / 1218 | 603 / 690 | 597 / 689 |
| 4 | 10240 (PLE key + value) | 1314 / 1674 | 1310 / 1671 | 720 / 820 | 714 / 795 |

(* the mean of one run has a 51 ms first-call outlier; its p50 is 58.)
- Direct sends the whole vector to each peer, so at 4 nodes it moves 3x the bytes of rsag and loses past 2 KB; at 2 nodes
  (one peer) it wins. Reduce-scatter / all-gather wins from 3 nodes up for every size that matters: 233 us against 303 us for
  the 2048-vector on 4 nodes.
- Spinning against blocking (`poll`): 3-15 us, within noise. In the engine spinning had 10-25 ms hiccups and, with pi1 as rank 0, 200 ms
  stalls on 1-2% of the tokens that blocking did not have (see 9.4): the default is blocking.
- Both algorithms add the vectors in rank order on every node, so every node ends with the same bits (the residual stream is
  replicated and must stay identical): checked in `tests/test_net.cpp`.
- The time per all-reduce in a loop is a wire-limited ~100 us per phase: a 4-node all-reduce of 8 KB is ~2 x 6 KB through
  each node's link. Halving the bytes (f16 partial sums) would take it to ~150 us but adds an error of its own to every layer;
  not done.

**7.2 The model of a token on four nodes** (*estimate*, 2026-12-09; the per-part numbers are step 9.3b's one-node
measurements, the syncs the all-reduce above). Qwen4 under the 9.4 split needs, for a token:
- per layer 2 all-reduces of the 2048-vector: after the DeltaNet (or attention) out-projection, and after the MoE (the
  experts and the shared expert's partial sums). 80 for 40 layers;
- 1 all-reduce of 10240 floats in the PLE layer (the key and value projections of each node's 4 table heads);
- 1 command broadcast of 16 B (rank 0's token) and 1 gather of each node's 64 best logits (512 B): ~0.05 ms and ~0.2 ms;
- the stream mixers: 0, if each node runs all of them.
That is 83 collectives (15 on the 6-layer model).

The mixers, replicated or split? A mixer costs 0.32 ms on one node (2.7 MB of products at 90% of 12 GB/s plus ~0.08 ms of
elementwise code), 81 of them in 40 layers: ~26 ms. Split over 4 nodes the products and elementwise work shrink to ~0.1 ms
but the mixer then needs 2 syncs (the 256-vector of the down projection and the 2048-vector of the weighted sum) at
~0.1 and ~0.23 ms: 0.32 ms, the same as replicated, before the stragglers' wait. Replicated.

Per node, the 40-layer model (ms): head 5.8 (23.3/4), DeltaNet products 14.3 and conv/state 3.9 (30 layers, /4), attention 4.5,
experts 15.5 (the busiest node's 3.16 of 8 on held-out text, 126.5 expert products a token at 0.123 ms), router + shared 2.7,
mixers 26.2, PLE 0.3, residuals 2.2: **75 ms of compute**. Syncs: the 83 collectives at the benchmark's 0.23 ms are 19 ms;
the 6-layer run (9.4) showed each all-reduce costing 0.43 ms inside the engine, ~0.2 ms more than in the loop (the nodes
arrive at a sync together only on average: the busiest node's experts, the follower starting 40 us after rank 0), so
**~35 ms**. Total ***estimate* ~110 ms a token, ~9 tok/s** (the 6-layer model through the same arithmetic: 20.5 ms with the
benchmark's syncs, 23.8 ms measured).
- Where it goes: mixers 24%, syncs 32%, experts 14%, DeltaNet 17%, head 5%. The two things to attack are the sync count
  and the replicated mixers' bytes, in that order.
- Two nodes: the same split in halves (the experts' placement collapses to `node_of * 2 / 4`).

**7.3 Built.** `src/net.hpp` (`Mesh`: TCP full mesh, `allReduce`, `broadcast`, `gather`, `barrier`, per-call timing, one
`exchange` primitive over non-blocking sockets so no message size deadlocks); `Qwen4Engine`'s cluster mode (9.4).
`make test` 84 passed on the Mac and pi4 (`tests/test_net.cpp`: 2-4 ranks over loopback, both algorithms, spinning and
blocking, odd sizes, 4 MB messages).

Constraint: pi1 browns out under load on its shared charger; pi4 throttled on under-voltage with 4 cores of sdot, not with
decode's 3 threads (see 9.4 for what happened in this step).

## Milestone 8: Qwen3-4B

Written 2026-11-30, taken ahead of milestone 7. Second model: `Qwen/Qwen3-4B` (the hybrid-thinking release,
`enable_thinking` like LFM3's). HF source in `../pi-engine/models/qwen3-4b`. Numbers marked *estimate* are
arithmetic until measured.

**The model.** A plain dense transformer: 36 layers, each GQA attention (32 query heads, 8 KV heads, head dim
128, RMSNorm on q and k per head, RoPE θ = 1e6 over the full head) and a SwiGLU MLP (2560 → 9728), pre-norms,
tied head, vocabulary 151 936. No conv layers, no sliding window, no output gate: a subset of what the LFM3
engine already does, so the kernels, thread pool, sampler and JSON grammar carry over unchanged.

**What is different, and what it costs** (*estimates*):

| | LFM3-1.7B | Qwen3-4B |
|---|---|---|
| Weights | 1.73 G | 4.02 G (tied head 0.39 G, 10%) |
| q4 GB / token | 0.97 | 2.26 |
| Decode ceiling at 12.4 GB/s | 13.8 tok/s | **~5.5 tok/s** |
| Prefill MAC / token at 150 GMAC/s | ~1.7 G, ~100 tok/s | ~4 G, **~37 tok/s** |
| KV cache, f16 | 12 KB / position | **144 KB / position** (36 × 2 × 8 × 128 × 2 B) |

- **Memory is the constraint, not speed.** A 4 GB Pi holds ~3.7 GB for us: 2.26 GB of q4 weights leave ~1.2 GB
  after the OS and scratch, so the f16 KV cache fits **~8K positions at most; default 4096** (0.6 GB). An
  int8 KV cache (blocks of 32 + scale, like the activations) would double that, step 8.6.
- **bf16 (8 GB) and q8 (4.3 GB) do not fit on a Pi.** Quality against bf16 (`pim-quality`) and the f32
  reference against HF run on the Mac only; on the Pi the q4 engine is checked against the q4 reference.
- HF transformers in f32 needs ~16 GB to produce the reference fixtures: fits the Mac's 24 GB, nothing else.

**8.0 Model files and the generic parts.** ✅ `pim-convert` needed one change: Qwen3 has no
`chat_template.jinja`, so the string `chat_template` of `tokenizer_config.json` is embedded under that name, and
`pim-inspect --verify` checks it against that string. 398 tensors: bf16 8.06 GB, q4 2.27 GB (worst q4 RMS error
0.101, as LFM3); both verify against the safetensors. The config is as expected (tied head, no bias, no sliding
window, plain RoPE θ 1e6) and every matrix is a multiple of 32 columns × 4 rows (2560, 4096, 1024, 9728, 151 936).

**8.1 Tokenizer.** ✅ Qwen's `tokenizer.json` differs from LFM3's in two places, both now handled:
- an **NFC normalizer** (`unicode::nfc`, `src/nfc_tables.cpp` from `tools/gen-nfc-tables.py`). HF `tokenizers`
  is on an older Unicode than Python's 15.1 (108 combining classes and one decomposition differ), so the tables
  start from `unicodedata` and are cut down by probing `tokenizers` itself: its NFD per code point, a mark's class
  only if it reorders past U+0345, a composition only if its NFC rebuilds it. The generator runs the same
  algorithm in Python on the tables and checks it against `tokenizers` on every code point (NFC and NFD), mark
  pairs and 300K random mark / jamo sequences; it catches a broken blocking rule or a missing reorder. Text
  without a code point NFC could touch (ASCII, most text) is not decomposed. NFC applies between added tokens.
- the split regex's **`\p{N}` takes one digit**: the pattern must be one of the two known ones, the digit count
  follows from it.
Check: `gen-tokenizer-fixtures.py` on Qwen3 (3065 texts, 992 of which NFC changes; with NFC off, exactly those
992 fail): identical ids to HF on the Mac and pi4, LFM3's 3072 too. Also visible: the vocabulary has 151 669
tokens and the embedding 151 936 rows (the padding ids must never be sampled), and the chat template is in
`tokenizer_config.json`, not `chat_template.jinja` (8.0 / 8.5 embed it).

**8.2 f32 reference.** ✅ `src/qwen3.hpp` (`Qwen3Reference`), the same shape as `Lfm3Reference`; both now
implement `ReferenceModel` (`src/model.hpp`, `createReference` picks by `model_type`) on shared f32 helpers
(`src/reference_ops.hpp`), so `pim-reference` and `pim-quality` take either model. `tools/gen-reference.py
<folder> <name>` replaces the LFM3-only script. Check: `make check-reference MODEL=models/qwen3-4b-bf16.pim
REFERENCE=tests/data/qwen3-reference.json`: 3 prompts (15, 17, 388 tokens), max logit difference 2.38e-4
(tolerance 2e-3), every layer's output within tolerance and the greedy continuations identical to HF f32; 2.3
tokens/s, 3 min on the Mac. LFM3's check is unchanged by the refactor (2.98e-4). Mac only: the bf16 file is
8 GB; on a Pi the reference runs on the q4 file for 8.3's checks.

**8.3 Engine, and one engine interface.** ✅ `src/engine.hpp`: `Engine` holds what both models share (options,
position, thread pool, int8 activations; `decode` / `prefill` / `evaluate` over a per-model `forward`;
`checkpoint` / `restore`, `vocabSize`, `kvBytesPerPosition`) and `createEngine` picks by `model_type`. The NEON
pieces moved from the LFM3 engine to `src/engine_ops.hpp`, with the f16 attention loop (`attendF16`) both use.
`src/qwen3_engine.hpp` (`Qwen3Engine`): every layer full attention, a checkpoint is just a position.
`ChatSession`, `pim-run`, `pim-chat`, `pim-serve`, `pim-quality` take any engine; the sampled logits stop at
the tokenizer's ids (Qwen3's 267 padding rows never come out), and `pim-run` adds `<|startoftext|>` only if
the tokenizer has it. `--context N`; by default physical memory less the model file and 1 GiB, over the KV
bytes per position, in steps of 1024 up to 32768: **5120 for Qwen3-4B q4 on a Pi 5** (144 KB per position),
32768 for LFM3 as before.
Checks:
- `tests/test_qwen3_engine.cpp`, a tiny random Qwen3: decode within 0.8% of `Qwen3Reference` through the same
  int8 kernels (the f16 cache moves activations across int8 steps); batches and prefill within 1e-4 of
  decode; a restored checkpoint identical to a fresh run. Breaking the engine (query RoPE skipped, wrong KV
  head, the cache shifted a slot) gives 19-54%: caught.
- `pim-quality` against the q4 reference, bench prompt (Mac): text KL 0.00080 (prefill 0.00075), top-1 98.5% /
  98.8%, ppl 20.98 / 20.93 (reference 20.98); chat (339 + 256 tokens) 0.00074 / 0.00079, 98.2% / 98.5%. The same
  int8 noise as LFM3.
- LFM3 unchanged on pi4: text 0.00078 / 0.00081, chat 0.0024 / 0.0025, as in 5.5.
- pi4: Qwen3 greedy text coherent, 4.2 tok/s decode and ~24 tok/s prefill (pi4 throttles; pi2's numbers in
  8.4). The first forward of a run pages the 2.27 GB file in from the SD card: seconds for a short prompt.

**8.4 Speed on a Pi.** `tools/bench.sh` for Qwen3; dllama's baseline from its own converter
(`qwen3_4b_q40`, it supports Qwen3) on the same Pi. Targets: decode within 10% of the ~180 ms floor (~5 tok/s),
prefill ~30 tok/s. pi2 has 4.4 GB of disk free and 3.2 GB of RAM available: the q4 file and dllama's q40
(~2.3 GB each) do not fit side by side, so one at a time or on another Pi. Quality table for q4 (and q4 with q8 head) against bf16, as in 5.1, on the Mac.

In progress. dllama's q40 file was already on pi2 (3.8 GB: its embedding is not q40), next to the 2.27 GB q4.
`tools/bench.sh pi2 models/qwen3-4b-q4.pim`, warm runs (the first run after a copy or a model switch pages the
file in from the SD card: prefill 22 tok/s):

| pi2, Qwen3-4B | Prompt (Evaluation) tok/s | Generation (Prediction) tok/s |
|---|---|---|
| dllama, q40, 4 threads | 4.50 | 3.44 |
| pi-infer, q4, 8.3's attention | 29.7 | 4.26 |
| **pi-infer, q4, grouped attention** | **34.7** | **4.72** |

- Decode was 195 ms per token at a short context and grew ~80 µs per position: attention, compute-bound (the
  cache's 144 KB per position read at 1.8 GB/s). Each query head walked its KV head's cache alone, 4 times
  per cache row with Qwen3's 32:8 heads, and the dot product was one dependent FMA chain.
- `ops::attendF16` now takes the query heads that share a KV head: each key and value is loaded and widened
  once for all of them, the scores use 8 independent FMA chains, the weighted sum keeps 16 dimensions of every
  head in registers across all positions. Tasks are KV heads. ~36 µs per position now. Qwen4's heads are
  interleaved with their gates, so it calls it a head at a time (as before).
- 211 ms per token at the bench's positions 330-600 against a floor of ~189 ms (2.27 GB of weights plus ~68 MB
  of cache at 12.4 GB/s): 11% over. A 4th thread for attention alone (8 KV heads in 2 each) gained 1%: not kept.
- LFM3 (16:4 heads), back to back on pi2: decode 11.36 tok/s against 11.11 before; quality on pi4 identical
  (text 0.00078 / 0.00081, chat 0.00240 / 0.00254). `tests/test_engine_ops.cpp`: the kernel against a scalar
  softmax for 1-7 heads, wrapping slots.
- Weights against bf16 (Mac, text half of the table; the chat half was not finished):

  | Format | GB | text KL | text top-1 | text ppl |
  |---|---|---|---|---|
  | bf16 | 8.06 | 0 | 100% | 20.75 |
  | q8 | 4.29 | 0.0006 | 99.4% | 20.75 |
  | q4, q8 head | 2.47 | 0.080 | 84.0% | 20.72 |
  | **q4** | 2.27 | 0.094 | 82.5% | 20.98 |
  | q4, q4_0 scales (= q40) | 2.27 | 0.112 | 82.5% | 21.35 |

To do: the chat half of the table, Qwen3's `engine:` / `prefill:` quality with the grouped kernel.

**8.5 Chat format.** Qwen3's `chat_template.jinja` written out by hand as LFM3's was: ChatML, the
generation prompt `<|im_start|>assistant\n` (thinking off appends `<think>\n\n</think>\n\n`), earlier turns'
reasoning dropped relative to the last real user query (tool responses travel as user turns and do not
count), tools as JSON lines in `<tools>` with Hermes instructions, calls as `<tool_call>\n{"name", "arguments"}\n
</tool_call>` (JSON, not LFM3's XML parameters). A `ChatFormat` per model behind `renderChat` /
`parseAssistantReply` / `ToolCallStream`. Fixtures from HF `apply_chat_template` as `lfm3-chat.json`.
Generation defaults from the embedded config (Qwen3: temperature 0.6, top-k 20, top-p 0.95).

**8.6 Serving.** `pim-chat` and `pim-serve` on Qwen3: the openai client (plain, streamed, tools, json_schema)
and Local Office, on the Mac and on a Pi. Then, if the context matters, the int8 KV cache.

Exit: Qwen3-4B q4 on one Pi with HF-identical tokenization and chat format, logits checked against HF on the
Mac, decode within 10% of its bandwidth floor and faster than dllama's q40, served by `pim-serve`.

## Milestone 9: Qwen4-35B-A3B on four Pis

Written 2026-12-04. Third model: `Qwen/Qwen4-35B-A3B`, text only. It depends on milestone 7: the model does not
fit on fewer than four Pis, so it needs the links measured, an all-reduce, and **pi1 and pi4 on their own
supplies**. Numbers marked *estimate* are arithmetic until measured. The n-gram table's lookup is worked out
and verified in [qwen4-ngram-lookup.md](qwen4-ngram-lookup.md).

**The model** (HF `config.json` and `modeling_qwen4_moe.py`, transformers 5.26.0.dev0). 56.8 G weights are
stored, but only ~3.3 G are used per token.

| Part | Weights | Per token |
|---|---|---|
| Routed experts: 40 layers × 256, SwiGLU 2048 → 512 | 32.2 G | 8 per layer, ~1.0 G |
| N-gram (PLE) table, before layer index 1 | 20.5 G | 16 rows of 128, no product |
| Gated DeltaNet ×30, attention ×10, 4-stream hyper-connections, shared expert, routers, PLE projections | ~1.8 G | all |
| Embedding, untied head (vocabulary 248 320) | 0.5 G + 0.5 G | 1 row + all |
| MTP head, vision encoder | 0.9 G + 0.5 G | skipped |

What is new compared with LFM3 and Qwen3:
- Gated DeltaNet linear attention. `../pi-engine/src/graphs/qwen35-graph.cpp` (Qwen 3.5) is a working example.
- Mixture of experts with top-8 routing and a sigmoid-gated shared expert.
- The residual is 4 streams of 2048 (`hc_count`). Each block mixes them down through a rank-256 gate and
  injects its output back with per-stream weights.
- The PLE layer: a hashed bigram/trigram lookup, a gate per stream, and a dilated depthwise conv.
- Attention with a sigmoid output gate, partial RoPE (64 of 256 dims, interleaved mrope sections), and only
  2 KV heads.
- The sparse-attention indexer can wait. It keeps at most 2048 tokens (`indexer_budget`), so below that
  context attention is exact without it.
- A 248k-vocabulary tokenizer with tiktoken-style merges (`tokenizer-compat/tokenizer.json`), plus a new chat
  template.

**Memory decides the format** (*estimate*). A Pi has 3.2–3.7 GB for us, ~14 GB over four.
- Experts at q4 are 18 GB, so they do not fit. They need ~2.5 bits per weight: 2 bits plus an f16 scale per
  32 weights is 10.1 GB, 2.5 GB per node.
- Everything else at q4 is ~1 GB, split four ways.
- Embedding rows are read from disk, like the n-gram table.
- That is ~2.9 GB per node. It does not fit on three nodes.
- Quality at 2.5 bits is the main risk. For reference, Unsloth's IQ2_XS has KL 0.16 and 85% top-1 against
  bf16. Ways to win some back:
  - per-block importance scales
  - q4 for the shared expert and the most-used experts
  - pruning rarely routed experts and spending the bytes on the rest

**Split across nodes** (*estimate*):
- Each node owns 64 experts per layer.
- DeltaNet and the shared expert are split by head (16 key and 32 value heads over 4).
- The 10 attention layers are split by query head, with the 2 KV heads replicated: their cache is 20 KB per
  position for the whole model.
- The head is split by vocabulary.
- The n-gram table is split by hash head: 4 heads, 4 reads per token and 2.9 GB of q4 rows per node, read with
  `pread`, not mmap.
- ~2 all-reduces per layer, ~80 per token.
- Per token, a node reads ~0.35–0.45 GB: ~30–40 ms at the measured 12 GB/s, plus the syncs.
- Ceiling ~15 tok/s; target ~8.

**9.0 Oracle and model files.** In progress.
- ✅ `ModelFile` also opens a Hugging Face folder in place: the safetensors mapped, the text files read (also
  from `tokenizer-compat/`). Tools taking a `.pim` take the folder too, so the f32 reference runs on the 114 GB
  bf16 checkpoint without a second copy.
- ✅ `DType::I64` for the PLE hash constants, which the checkpoint stores.
- ✅ The bf16 checkpoint is in `../pi-engine/models/qwen4-35b-a3b` (33 shards, 106 GiB).
- ✅ **The n-gram table as one file per node** (`src/ngram_file.hpp`): `pim-convert <folder> <prefix> --ngram
  [--dtype f32|bf16|q8|q4] [--nodes 4] [--node K]` writes `<prefix>-node<k>.ngram`, node k's heads (4 of 16):
  a contiguous range of rows, each row whole inside a 4 KiB page, so a lookup is one `pread` of one page.
  Rows are f32, bf16, q8 (34 B per 32) or q4 (18 B per 32, ggml's q4_0 layout with the best-fit scale).
  - `pim-reference --ngram a,b,c,d` reads the table from those files. The reference checks that together they
    hold each head exactly once, and that every file's rows are its heads' rows in this model.
  - Check: the tiny model through 4 (and 2) f32 node files gives the same 8.34e-7 against HF as with the table in
    the model. Missing, overlapping and truncated files are refused.
  - The real table at q4: four files of 2.93 GB (heads 4n..4n+3, ~40.0M rows each) in 90 s on the Mac. 20k
    random rows per file read back equal to the checkpoint's row encoded on its own. Relative RMS error of a
    row against bf16: 0.0815. Whether that costs quality shows only once the full model runs (9.1); q8 (5.4 GB
    per node) is the fallback.

**9.1 f32 reference.** `src/qwen4.hpp` (`Qwen4Reference`).
- ✅ **Tiny random model against HF.** `tools/gen-qwen4-tiny.py` writes a random Qwen4 in the checkpoint's own
  layout (fused experts, the n-gram table in shards): 4 layers, 8 experts, the real vocabulary and tokenizer.
  `tools/gen-reference.py`, pinned to transformers 5.26.0 (whose modeling file equals main's), now refuses to
  run if HF finds no weight to load. For PLE models it adds a 4th prompt with `<|endoftext|>` inside, which
  exercises the n-gram hash's EOS cut.
  - `make check-reference MODEL=models/qwen4-tiny REFERENCE=tests/data/qwen4-tiny-reference.json`: 4 prompts
    (29, 19, 388, 17 tokens). Max logit difference **8.3e-7**, every layer's output within tolerance, greedy
    identical.
  - Breaking it is caught each time (66–128 of the checked logits fail, 0.11–0.75 apart). The breaks tried:
    PLE conv dropped, its dilation dropped, gate sign dropped, EOS cut dropped, RoPE over the whole head,
    DeltaNet decay dropped, top-k not renormalised, attention output gate dropped, shared-expert gate dropped,
    the stream mixer's 1/hc dropped.
  - LFM3's check is unchanged (2.98e-4).
- Positions are capped at `indexer_budget` (2048). Up to there the sparse attention keeps every token, so
  full attention is exact.
- ✅ **Truncated real model against HF.** `tools/gen-qwen4-truncated.py` keeps real layers 0, 1 (the PLE layer)
  and 3 (attention), renumbered, with the real embedding, final mixer and head: 3.6 G weights, ~15 GB as f32 in
  HF. It leaves the 41 GB table out. HF builds a tiny stand-in table, which `gen-reference.py --ngram-table
  <checkpoint>` replaces with one that reads the rows it asks for from the checkpoint. Only the storage changes;
  the hash buffers are the checkpoint's own, and the script asserts that.
  - `pim-reference models/qwen4-truncated --check tests/data/qwen4-truncated-reference.json --ngram <the 4 bf16
    node files>`: 4 prompts, max logit difference **2.4e-5** (logits up to 4.5), greedy identical.
  - The same through q8 node files: most positions 0.005–0.01 off, two at 0.13–0.15. Through q4: up to 0.34,
    and 11 of the 77 recorded positions change their argmax (none with q8).
    In 3 layers the n-gram layer weighs far more than in 40, so this does not settle the table's format. The
    gates are all strongly negative, so the signed sqrt is not what amplifies errors. The conv branch rmsnorms
    the gated value back to unit scale, so a row's relative error passes through it undamped. The spikes are
    probably MoE routing flips; not checked.
- ✅ **Qwen4's tokenizer.** Its split pattern is Qwen3's with combining marks inside words (`[\p{L}\p{M}]+`,
  `[^\s\p{L}\p{M}\p{N}]+`), and it has no NFC. `CharClass::Mark` is new in the generated tables. A mark is
  found by probing Qwen4's own pre-tokenizer: a character that is "other" under LFM3's pattern but joins "a" under
  Qwen4's. The 831 existing ranges are unchanged; 321 mark ranges are new. Under the LFM3 and Qwen3 patterns a
  mark stays "other".
  - `gen-tokenizer-fixtures.py` on Qwen4 (`tests/data/qwen4-tokenizer.json`): 3049 texts, identical ids. With
    marks left out of words, 714 of them fail. LFM3 (3072) and Qwen3 (3065) are unchanged.
- ✅ **The full model through our reference**, the experts paged from the SSD through the mapped checkpoint, the
  table from the bf16 node files: "The capital of Italy is" → " Rome, a city that has been inhabited since
  around 1000 BC and is situated in the central-western". 1.7 tokens/s on the Mac (24 GB).
  - `pim-quality` takes `<model>#ngram=<prefix>` to read a Qwen4 model's table from node files, so table formats
    compare like weight formats.
- **The table's format on the full model** (`pim-quality`, `tests/data/bench-prompt.txt`, 331 tokens; the
  reference reads bf16 node files; 7.6 min on the Mac):

  | table | per node | mean KL | max KL | top-1 | ppl |
  |---|---|---|---|---|---|
  | bf16 | 10.2 GB | 0 | 0 | 100% | 6.736 |
  | q8 | 5.5 GB | 0.0107 | 0.79 | 96.7% | 6.799 |
  | q4 | 2.9 GB | 0.0296 | 1.96 | 94.6% | 6.738 |

  - The table is sensitive. q8's rows are only 0.53% off (relative RMS), but it already costs KL 0.011. For
    comparison, q8 on all of LFM3's weights costs 0.0004. The likely reason is the PLE conv branch: it rmsnorms
    the gated value back to unit scale, so a row's error enters the residual undamped at layer 1. The q8 and q4
    files are not at fault: 20k sampled rows per file equal the checkpoint's row encoded on its own.
  - One text of 331 tokens, so the perplexities are noise (q4 below q8). The decision waits for 9.2, where the
    q2 experts will cost far more than either. q4 fits the plan's SD-card budget; q8 if a node has room.

**9.2 The low-bit expert formats and their kernels.** Formats and quality measured on the Mac, kernel speed on pi2.
- ✅ **Three formats**, all packed four rows interleaved for `sdot` like q4/q8 (layouts in `src/quant.hpp`,
  codes and kernels in `src/quant_lowbit.*`, `src/kernels_lowbit.*`). Codes are two's-complement fields, so the
  kernel moves them to the top of a byte (the field × 64 or × 32), dots them as int8 and shifts the factor out
  of the integer sum. An odd level 2s+1 is `2·sum(s x) + sum(x)`, and the block's `sum(x)` is already computed.

  | dtype | codes | scales | bits/weight | experts, whole model | per node of 4 |
  |---|---|---|---|---|---|
  | `q2` | 2 bit, levels ±1, ±3 × d | f16 d per 32 | 2.5 | 10.1 GB | 2.52 GB |
  | `q2k` | 2 bit, w = d·sc·u − dmin·m | per 32: 4-bit sc and m; per 256: f16 d, dmin | 2.375 | 9.6 GB | 2.39 GB |
  | `q3k` | 3 bit, levels ±1, ±3, ±5, ±7 × d·sc | per 32: 4-bit sc; per 256: f16 d | 3.1875 | 12.8 GB | 3.21 GB |

  (q4 is 4.5 bits: 18.1 GB, 4.5 GB per node. 32.2 G expert weights.) `q2k` and `q3k` work on super-blocks of
  256 weights along a row; the experts' rows (2048 and 512) allow that. The levels ±1, ±3 are the right 2-bit
  grid: on gaussian blocks of 32 the relative RMS error is 0.328 against 0.370 for the levels {−2, −1, 0, 1}
  with the same best-fit scale (`tests/test_quant.cpp` prints the formats' errors: q2 0.327, q2k 0.314, q3k
  0.172, q4 0.081). Scales are searched like q4's best fit: candidate scales refined by least squares, with the
  scale rounded as stored (q2k's affine fit follows ggml's `make_qkx2_quants`).
- ✅ **Conversion.** `pim-convert <folder> <out.pim> --experts q2k [--experts-down q3k]` writes the fused expert
  tensors `[experts, rows, cols]` as that many packed matrices one after the other (quantized tensors may be
  rank 3 now: `tensorBytes` takes the last two dimensions as the matrix) and leaves everything else at `--dtype`.
  `Qwen4Reference` reads them and also does `quantizeExperts(gate_up, down)`: each expert is quantized from the
  checkpoint when first used and kept, so `pim-quality <model>#experts=q2k,q3k` measures the experts' format
  on the bf16 checkpoint with nothing converted (all other weights stay bf16 → f32, so the KL is the experts
  alone). Checked on the tiny model: the on-the-fly candidate and a converted file give the same KL.
- ✅ **Kernels** (`matvec` for q2, q2k, q3k; prefill `matmul` has none, as experts see a handful of tokens). Each
  is checked in `tests/test_kernels.cpp` against the scalar sum over the dequantized weights (1e-5 relative),
  and `tests/test_quant.cpp` pins every layout against matrices built by hand from the documented bytes.
  `make test`: 75 passed.
- ✅ **Kernel speed, Mac** (`pim-bench --experts q4,q2,q2k,q3k --threads 4`: a token is 8 random experts × 40
  layers, 1 GB pool, gate_up of the 8 in one parallel step, then the down projections in one; best of 5):

  | format | 1 thread | 2 | 3 | 4 | at 4 threads |
  |---|---|---|---|---|---|
  | q4 (4.5 b) | 10.5 ms | 7.0 | 6.9 | 6.9 | 83 GB/s, 147 Gweights/s |
  | q2 (2.5 b) | 13.1 ms | 6.7 | 4.5 | 3.9 | 81 GB/s, 258 Gweights/s |
  | q2k (2.375 b) | 19.1 ms | 9.7 | 6.5 | 4.9 | 61 GB/s, 205 Gweights/s |
  | q3k (3.1875 b) | 29.5 ms | 14.9 | 10.1 | 7.7 | 52 GB/s, 131 Gweights/s |

  This is all 8 experts × 40 layers, the whole model's work; a node's quarter is a quarter of it. The Mac is
  limited by instructions, not memory (q4 stops scaling at 2 threads, the low-bit formats scale), so these are
  ceilings for the unpacking, not for a Pi. *Estimate* for a Pi, where `sdot` is ~2 per cycle per core and the
  4-thread memory ceiling is ~12 GB/s: q2 takes ~30 instructions per 128 weights (15 cycles), q3k ~54 (27
  cycles), so four cores unpack ~20 and ~17 GB/s, above the memory ceiling: expect all three formats to be
  bandwidth-bound there, as q4 is. To be measured.
- ✅ **Kernel speed, Pi** (pi2, 2026-12-09, same command, not throttled). ms per token for the whole model's
  expert work (a node does about a quarter):

  | format | 1 thread | 2 | 3 | 4 | at 4 threads |
  |---|---|---|---|---|---|
  | q4 (4.5 b) | 70.3 | 48.2 | 46.9 | 49.6 | 11.4 GB/s |
  | q2 (2.5 b) | 62.4 | 33.6 | 26.4 | 28.9 | 10.9 GB/s (11.9 at 3) |
  | q2k (2.375 b) | 89.2 | 45.6 | 31.4 | 25.7 | 11.6 GB/s |
  | q3k (3.1875 b) | 112.8 | 56.6 | 39.1 | 33.3 | 12.0 GB/s |

  - All three reach the ~12 GB/s memory ceiling, as estimated, but q2k and q3k need all 4 cores to get there
    (q2: 3). One core unpacks only 3.4–5 GB/s, so the unpacking does cost: decode has no core to spare for
    anything else while the experts run.
  - Speed does not pick the format. At q3k a node's average share is ~8 ms per token, ~14 ms on the busiest of
    the four (3–4 of the 8 experts instead of 2): well inside the 30–40 ms per-node budget.
- ✅ **Quality** (`pim-quality`, `tests/data/bench-prompt.txt`, 331 tokens, reference = bf16 checkpoint + bf16
  table, candidate = the same with the experts quantized; ~11.5 min per candidate on the Mac, one at a time
  as the quantized experts take 10–13 GB):

  | experts | bits | per node | mean KL | max KL | top-1 | ppl |
  |---|---|---|---|---|---|---|
  | bf16 | 16 | | 0 | 0 | 100% | 6.736 |
  | q3k | 3.19 | 3.21 GB | 0.117 | 2.75 | 89.4% | 7.001 |
  | gate_up q2k, down q3k | 2.65 | 2.66 GB | 0.210 | 5.04 | 84.3% | 7.340 |
  | q2k | 2.375 | 2.39 GB | 0.280 | 7.80 | 80.4% | 7.507 |
  | q2 | 2.5 | 2.52 GB | 0.337 | 2.56 | 77.0% | 7.173 |

  - Two bits is as bad as the plan feared: 0.28–0.34 KL, top-1 77–80%, against Unsloth's IQ2_XS at 0.16 and 85%
    (which uses an importance matrix, and is not the same text). q3k, at the budget's edge, is 0.117 and 89%.
  - The offset format wins at fewer bits: q2k (2.375) is better than q2 (2.5) in KL and top-1, though its worst
    position is much worse (7.8 against 2.6). Perplexity ranks the other way (7.51 against 7.17) on one text of
    331 tokens: noise, as with the table's q4.
  - The down projections are worth the extra bit: q3k for them alone (+0.27 bits on average) cuts q2k's KL from
    0.28 to 0.21.
  - The experts cost far more than the table (q4 table: 0.030).
  - One `--chat` run (the same text as the user turn, 339 prompt tokens, then the reference's greedy answer of
    128 tokens, all 467 positions scored), gate_up q2k + down q3k: **mean KL 0.488, max 11.98, top-1 69.8%**.
    Worse than the 0.210 on the plain text, as q4 on LFM3's chat was (the answer is the model's own text, where
    it is sure of itself, so an error in the experts shows). Only this format was run.
  - The truncated real model (3 layers, 1.5 kB of text) ranks them the same: q2 0.0118, q2k 0.0078, q3k 0.0026,
    q4 0.0007, q8 0.00002 (KL).
- Not done, in the order that is likely to pay:
  - activation-weighted scales (the imatrix idea): needs calibration activations per expert;
  - q2k with 16-weight sub-blocks (ggml's Q2_K, 2.625 bits): needs sums of the activations per 16;
  - q3k and q2k mixed by layer or by expert use (rarely routed experts at 2 bits, the rest at 3);
  - the prefill kernels, and `pim-quality kernels:` on the full model (the
    int8 activations add to the weights' error; only the tiny model was compared).

**9.2b Which experts are used, where they live, and a q3k/q2k mix that fits.** Budget: 3.0 GB of experts per node
(12 GB in all; q3k everywhere is 12.8 GB). Measured on the Mac with the full model.
- ✅ **Router log.** `Qwen4Reference::onRoute` reports the 8 experts and their weights of every layer of every
  forward. `pim-route <model> out.route --ngram <prefix> --max-tokens 350 <text>...` runs the reference over
  texts (each its own sequence) and writes them (`tools/pim-route.cpp`); `tools/route-analysis.py` reads the log.
  Corpus (`tools/route-corpus.py`, slices of this repository's docs, sources and fixtures): 10 train texts, 3
  held-out ones (prose, code, a chat-fixture mix), 13 × ≤350 tokens: **3438 train tokens, 989 held out** (the log
  cuts each text at 350 tokens; the quality runs below read the whole held-out texts, 1129 tokens). Time: ~1.1
  tokens/s while the Mac was also busy, ~2 tokens/s alone, so one pass over 4400 tokens took 66 min; it scales
  linearly with tokens (about 0.5 s per token, the experts paged from SSD). More text is the way to firm up the
  placement below, which gained less on held-out text than on the text it was fitted to.
- ✅ **Usage is skewed, but not by much.** Share of a layer's routings on its N most-used experts (mean over the
  40 layers, with [min..max] of the layers; experts ranked on train, scored on held-out):

  | N of 256 | train | held out | uniform |
  |---|---|---|---|
  | 8 | 18.8% [10.0..29.0] | 18.2% | 3.1% |
  | 32 | 47.0% [28.5..60.5] | 44.7% | 12.5% |
  | 64 | 66.7% [47.8..78.8] | 64.7% | 25.0% |
  | 128 | 87.9% [75.2..94.8] | 86.5% | 50.0% |
  | 192 | 97.7% | 96.8% | 75.0% |

  Entropy is 0.89 of uniform (0.83–0.96 by layer); 276 of 10240 experts were never routed on 3438 tokens. The
  most concentrated layers are 19, 24, 6, 31, 32 (top 32 hold 56–61%). The ranking carries over to unseen text
  (held-out columns): a hot expert stays hot. No expert can be dropped, but the rare quarter matters little.
- ✅ **Load balance over 4 nodes.** Per layer a token's 8 experts fall on 4 nodes; the layer waits for the busiest
  node (ideal 2). Mean of that maximum over (token, layer), p90 over the same, and the per-token sum over the 40
  layers (ideal 80 experts):

  | placement (64 experts of a layer per node) | train max/layer mean, p90 | **held out** mean, p90 | held out per-token sum, mean / p90 |
  |---|---|---|---|
  | contiguous (0–63, 64–127, ..) | 3.53, 5 | **3.55, 5** | 141.9 / 148 (1.77×) |
  | interleaved (e mod 4) | 3.50, 4 | 3.48, 4 | 139.4 / 145 |
  | usage snake (balances each node's use) | 3.47, 4 | 3.47, 4 | 138.9 / 145 |
  | **snake + swap search on co-use** | 2.99, 4 | **3.16, 4** | **126.5 / 133 (1.58×)** |
  | random equal split (mean of 5) | 3.50 | 3.51 | |

  - Contiguous placement is as good as random: the router has no locality in expert numbers. Decode waits for
    3.5 experts per layer, not 2 (1.77× the ideal).
  - Balancing by usage alone gains nothing (use is not the problem, co-use is: which experts one token picks
    together). A swap search per layer (8000 random swaps of experts between nodes, kept when the mean of the
    busiest node's load over the train tokens does not rise) cuts the busiest node from 3.55 to **3.16** on held-out
    text (−11%; per-token sum 141.9 → 126.5, p90 148 → 133). It reaches 2.99 on the text it was fitted to, so
    a third of its gain on train is overfitting; the held-out gain is real. Placements are per layer and cost
    nothing: each node holds 64 experts of every layer, as now, only different ones (`plans/placement.json`:
    `node_of[layer][expert]`).
  - Not tried: replicating hot experts on 2 nodes (costs RAM), or unequal expert counts per node and layer.
- ✅ **A per-expert dtype plan.** `src/expert_plan.hpp`: a text file, `default <gate_up> <down>` then
  `<layer> <expert> <gate_up> <down>` for each that differs. `pim-convert --experts-plan <plan>` writes each expert as
  its own two tensors in its dtypes (`...mlp.experts.E.gate_up_proj` / `.down_proj`; `Qwen4Reference` reads either
  form), `pim-quality <model>#experts=@<plan>` quantizes from the checkpoint the same way. On the tiny model a plan
  of q2/q4/q8/bf16 experts gives the same KL through a converted file and on the fly.
  `route-analysis.py --plan-out` builds plans: per node, under the chosen placement, the experts are ranked by the
  share of their layer's routing weight (train text) and the most-used get q3k until the node's bytes reach 3.0 GB;
  the others stay q2k. An expert is 0.934 MB at q2k and 1.253 MB at q3k, a node's 2560 experts 2.39–3.21 GB.
  - **Mix A** (`plans/mix-both-searched.plan`): both matrices of an expert at q3k or q2k: **7624 of 10240 experts
    (74.5%) at q3k**, 3.000 GB on each of the 4 nodes, 2.98 bits/weight. The q3k experts take 97.5% of the
    held-out text's routing weight.
  - **Mix B** (`plans/mix-down-searched.plan`): down q3k for every expert, gate_up q3k for the 6320 most-used (61.7%),
    q2k for the rest: 3.000 GB per node.
  - Both under the contiguous placement too (`*-contiguous.plan`: the same counts, 3.000 GB per node, 97.5% /
    94.1% of the held-out routing weight on q3k).
- ✅ **Quality on held-out text** (the three held-out texts, 1129 tokens, against the bf16 checkpoint, experts
  alone; `--ref-cache` stores the reference's logits, so each candidate takes ~20 min). Mean KL / top-1 / ppl
  (reference ppl 10.546, 2.456, 455.96):

  | experts | per node | prose (436 tok) | code (404) | chat mix (289) | all 1129 tokens |
  |---|---|---|---|---|---|
  | q3k everywhere | 3.21 GB | 0.136 / 82.6% / 11.14 | 0.080 / 94.3% / 2.52 | 1.107 / 70.9% / 222.8 | 0.364 / 83.8% |
  | **mix A** (q3k 74.5%) | 3.00 GB | 0.136 / 82.8% / 11.05 | 0.092 / 93.6% / 2.50 | 1.138 / 68.5% / 224.5 | **0.377 / 83.0%** |
  | mix B (down q3k) | 3.00 GB | 0.141 / 82.6% / 11.12 | 0.089 / 93.8% / 2.52 | 1.144 / 69.6% / 194.2 | 0.379 / 83.3% |
  | gate_up q2k, down q3k | 2.66 GB | 0.227 / 75.9% / 11.49 | 0.154 / 88.6% / 2.63 | 1.941 / 60.9% / 92.0 | 0.640 / 76.6% |
  | q2k everywhere | 2.39 GB | 0.274 / 75.2% / 11.40 | 0.190 / 89.4% / 2.67 | 2.791 / 55.4% / 65.8 | 0.888 / 75.2% |

  - **Mix A keeps nearly all of q3k's quality in 3.0 GB**: 0.377 against 0.364 (+3.6%), top-1 83.0 against 83.8%, and is
    far from q2k's 0.888. The 26% of experts at q2k are the rarely used ones.
    Mix B (down at q3k for all) is as good (0.379) and is not better; the split does not matter at this budget.
  - The chat mix is odd text (tiny fixture chats, ppl 456) and dominates the all-token mean; per text the ranking is
    the same on prose and code (code: mix A 0.092 against q3k 0.080). Differences of 0.005–0.01 on 300–400 tokens are
    within noise; the gaps to the 2-bit rows are not.
  - These KLs are higher than the 0.117 / 0.28 measured on `bench-prompt.txt` (q3k / q2k): the texts differ.
    Compare rows within a text.
  - The q2k floor on this text is 0.888 and q3k's 0.364: the mix recovers (0.888 − 0.377) / (0.888 − 0.364) = 97% of
    the gap, with the importance taken from other texts.
- Not done: a mix searched for the best 3.0 GB (importance from quality, not usage: a layer's sensitivity differs; the
  first and last layers were not tried at q3k preferentially), more routing text for the placement, activation-weighted
  scales, replication of hot experts, the same on the Pis.

**9.3 One-node engine.** `Qwen4Engine` (`src/qwen4_engine.*`, kernels in `src/qwen4_kernels.*`).
- ✅ **Truncated model:** `pim-convert <checkpoint> models/qwen4-t6-mixA.pim --dtype q4 --layers 0,1,2,3,4,5
  --experts-plan plans/mix-both-searched.plan`: real layers 0–5 renumbered, the real embedding and head, q4 matrices,
  mix A's experts, 2.59 GB. It holds every block kind: the PLE layer 1, the attention layer 3, DeltaNet, MoE in every
  layer. 8 layers would be ~3.15 GB, too big for one Pi. The n-gram table comes from the four q4 node files (11.7 GB).
- ✅ **The engine:** 4-stream mixers, DeltaNet (f32 state, causal conv), attention (f16 cache, output gate, partial
  RoPE), top-8 routing, the gated shared expert, the low-bit expert kernels. The 16 n-gram rows are read with pread on
  a helper thread from when the token arrives, so the read overlaps layer 0. `checkpoint`/`restore` and a per-part
  profiler are in.
  - Skipped: batched prefill. `prefill` runs a token at a time; the low-bit formats have no matmul kernel, and each
    token picks different experts.
- ✅ **Check** (`pim-quality kernels: engine: prefill:` on a 510-token text): engine against the reference on the same
  weights, mean KL 0.00133, max 0.0525, top-1 93.7%; prefill identical. The 6-layer model is a poor predictor (ppl
  ~31000), so near-tied logits probably explain the top-1; not confirmed. `make test` 79/79 on the Mac and pi2.
- ✅ **Speed on pi2** (`pim-qwen4-bench --threads 4 --tokens 128`, not throttled, the model already in the page cache):
  **16.6 tok/s, 60.1 ms per token** against a floor of 42.7 ms (512 MB read per token at 12 GB/s).

  | part | ms/token | MB/token | floor ms | of floor |
  |---|---|---|---|---|
  | head (248k × 2048, q4) | 25.05 | 286 | 23.8 | 95% |
  | DeltaNet ×5 (projections) | 14.02 | 94.5 | 7.9 | 56% |
  | experts (48 a token, mix A) | 11.45 | 57.3 | 4.8 | 42% |
  | stream mixers ×12 | 5.01 | 28.3 | 2.4 | 47% |
  | attention, router + shared, PLE compute, PLE read wait | 4.32 | | | |

  - The one big matrix runs at the floor; the small ones (0.4–17 MB) at 42–56%. That is the first thing to fix.
  - **Cold, the experts come from the SD card.** The weights are mapped; right after the n-gram files were copied the
    page cache held the table, not the model, and decode ran at 6.1 tok/s (experts 115 ms). On a node the table's
    preads also go through the page cache and can push rarely routed experts out. So: weights read into memory (or
    mlock'd), n-gram reads with O_DIRECT (rows are already in whole 4 KiB pages).
- **The full model on one of four nodes** (*estimate*, from this table at today's efficiency):
  - head / 4: ~6 ms
  - experts: 40 layers at the busiest node's 3.16 of 8: ~30 ms (floor 12.6)
  - DeltaNet: 30 layers / 4: ~21 ms (floor 11.8)
  - attention 10 layers / 4, router and shared expert, PLE: ~10 ms
  - stream mixers: 4.7 MB a layer, ~33 ms if every node runs all 40 layers' (floor 15.7), ~8 ms if split
  - Total ~100 ms plus ~80 syncs, ~8–9 tok/s; ~60 ms plus syncs (~13 tok/s) if the small products reached the floor.
    The mixers decide 9.4's design as much as the experts: replicated, they are as many bytes as a node's experts.

**9.3b Resident weights and the small products.** (`src/resident_weights.*`, `tools/pim-qwen4-bench.cpp`)
- ✅ **Weights independent of the page cache.** `Qwen4Engine` reads every tensor but the embedding (a token reads one row)
  with O_DIRECT into anonymous memory (`ResidentWeights`; plain reads plus fadvise DONTNEED where O_DIRECT is not
  available), so the model is in RAM once and the page cache never holds it. mlock is tried and fails for an
  unprivileged user (limit 8 MB); the Pi has 2 GB of zram swap, but nothing was swapped out in any run (VmSwap 0).
  The n-gram files are read with O_DIRECT too (a row's whole 4 KiB page, aligned; plain pread if the file system
  refuses), by 4 reader threads in parallel: one 4 KiB SD read waits ~0.3 ms and 16 in a row did not fit under layer
  0 (PLE wait 1.2 -> 0.7 ms; 8 readers were worse, 1.5 ms).
  - Load from the SD card: 25-33 s for 2.18 GB (~80 MB/s). pi2 page size is 16 KiB.
  - After `drop_caches`: decode at warm speed, **19.9 tok/s steady over 1000 tokens** (250-token windows 19.89-20.03),
    RSS flat at 2255-2258 MB, 67 MB read from storage in all 1000 tokens = the n-gram pages (64 KB a token), no weight reads.
  - Under cache pressure (3 n-gram files, 8.8 GB, `cat`ed to /dev/null during decode): resident 12.7 tok/s throughout
    (RSS 2250 MB; the slowdown is the SD card shared with the n-gram reads); mapped 3.4 tok/s for the first 100 tokens
    (595 MB re-read from the card), then 11.3-11.7.
  - Warm, mapped and resident run at the same speed (50.1-50.2 ms); the gain is that the speed does not depend on the cache.
    Greedy output over 1000 tokens is identical (same hash).
- ✅ **Small products: measured, then mostly not a problem.** `pim-qwen4-bench --shapes` (random matrices of the
  engine's shapes, 384 MB of copies so that every product streams from DRAM, 4 threads):
  0.4-1.2 MB products (mixer 8192x256, experts q3k/q2k) reach 12.2-13.3 GB/s, one per step or 8 in a step;
  9.4 MB (DeltaNet qkv) 11.2-11.7; the 4.7 MB DeltaNet out 9.4-10.8; a 36 MB piece of the head 12.0.
  So per-product sync and thread splitting cost little (a 34 us expert product is at 12.4 GB/s), and fusing 8 products in
  a step gains nothing. The 42-56% of 9.3 was the cold-ish mapped run: with the model resident the same products
  run at 80-90% of the floor in the engine.
- ✅ **Elementwise work.** The scalar `exp` of sigmoid/silu (8192 values a mixer, the 8192 conv channels, gates) is now
  NEON (`sigmoidInPlace`, `siluInPlace`, `siluMul` in `src/qwen4_kernels.*`, degree-6 polynomial, relative error ~1e-6,
  unit-tested): mixers' elementwise part 1.13 -> 0.8-0.95 ms.
- **Per-part table** (pi2, 4 threads, 256-1000 tokens, not throttled; floor at 12 GB/s):

  | part | MB/token | floor ms | before ms | after ms | of floor |
  |---|---|---|---|---|---|
  | head | 286 | 23.84 | 25.05 | 23.3 | 102% |
  | DeltaNet projections (x5) | 95.4 | 7.95 | 14.02 (with conv, state) | 9.5 | 83% |
  | DeltaNet conv + state (f32 state read and written: 21 MB) | 21.0 | 1.75 | (above) | 2.6 | 67% |
  | experts (48 a token) | 57.3 | 4.78 | 11.45 | 5.9 | 81% |
  | stream mixers: products (x12) | 32.7 | 2.72 | 5.01 (with elementwise) | 3.0 | 91% |
  | stream mixers: elementwise | | | | 0.9 | |
  | attention (projections, scores) | 16.1 | 1.34 | | 1.75 | 77% |
  | router + shared expert | 12.4 | 1.04 | | 0.9 | |
  | PLE compute / n-gram read wait | 12.0 | 1.00 | | 1.1 / 0.8 | |
  | **token** | 512 (+21 state) | 42.7 (44.4) | 60.1 | **50.1** | 85% (89%) |

  - Decode is within 17% of the weights-only floor and 13% of the floor with the DeltaNet state's traffic (the state
    is bytes too). Run to run it moves between 49 and 55 ms with the same binary (where the OS puts the pages: the
    open question on bandwidth below), 50.1-50.9 in nine of eleven runs.
  - What is left is spread thin: DeltaNet state and conv 0.9 ms over its floor, the products at 80-90%, the PLE wait.
- ✅ **Check** (`pim-quality kernels: engine: prefill:`, 510 tokens): mean KL 0.00115, max 0.0179, top-1 94.9% (9.3: 0.00133).
  `make test` 81/81 on the Mac and pi2.
- **Full model on one of four nodes** (*estimate*): unchanged from 9.3 except that the mixers' 12 products cost 90%
  of their floor, so ~25 ms for the experts + head + DeltaNet share plus mixers ~8-33 ms by how 9.4 splits them.

**9.4 Four nodes.** Qwen4Engine on milestone 7's all-reduce (`src/qwen4_engine.*`: `Qwen4Cluster`, `ExpertPlacement`, `follow()`;
`src/net.*`; `tools/pim-qwen4-cluster.cpp`). Checked on the truncated model, 2026-12-09; the full model's quality against the
Mac reference waits for the full model on the Pis.
- ✅ **The split.** Node k of N (1, 2 or 4) holds, copied out of the mapped model file into its own memory (a page-cache
  DONTNEED after loading; nothing else of the file stays resident but the embedding's mapped pages):
  - experts: those with `node_of[layer][expert] * N / 4 == k` (`plans/placement.json`), the others never read;
  - DeltaNet: key heads [4k, 4k+4) and value heads [8k, 8k+8): the matching rows of `in_proj_qkv`, `z`, `b`, `a`, columns of
    `out_proj`, channels of the conv and the recurrent state; the out-projection's partial sum is all-reduced;
  - attention: query heads [4k, 4k+4) (rows of `q_proj`, columns of `o_proj`) and the one KV head they use (heads 0..7 use
    KV head 0, 8..15 KV head 1: nodes 0 and 1 hold head 0's cache, nodes 2 and 3 head 1's: no node holds the full 20 KB a
    position, none projects the other head);
  - shared expert: a quarter of its 512 intermediate width (rows of gate and up, columns of down); its partial output is
    summed into the experts' one all-reduce;
  - router, stream mixers, norms, embedding: whole on every node (the router's choice and the residual stream are the same
    on every node because the all-reduce gives the same bits, so no node needs telling which experts to run);
  - PLE: the table heads of the node's n-gram file (4 of 16 rows, 4 preads a token) and the matching columns of the key and
    value projections; their 10240 partial outputs are all-reduced once;
  - head: a quarter of the vocabulary (62080 rows); each node sends rank 0 its 64 best logits (512 B), the engine returns -inf for
    the rest (greedy is exact, top-k/top-p sampling exact up to 64 candidates; `topK 0` gathers every logit, 250 KB a node).
  Rank 0 takes tokens: before each decode it broadcasts a 16-byte command, the other ranks `follow()`. Slices of q4 matrices by
  rows are contiguous byte ranges and by columns (blocks of 32 inside every row group) a copy per row group; only q4/q8 can
  be cut by columns, which is all that needs it.
- ✅ **Equality with the one-node engine.** `pim-qwen4-cluster --single --dump` writes the one-node logits of 41 positions (25
  prompt tokens, 16 greedy tokens); `--compare` feeds the same tokens through the cluster and compares the whole logits
  (`topK 0`). One-node reference on the Mac (t6 model, q4 n-gram files); max |logit difference| / mean KL / max KL / greedy
  agreement:

  | candidate | max diff | mean KL | max KL | argmax agrees |
  |---|---|---|---|---|
  | 4 local processes, loopback, reduce-scatter/all-gather | 0.995 | 0.0010 | 0.0181 | 40 / 41 |
  | the same, direct all-reduce, blocking | 0.995 | 0.0010 | 0.0181 | 40 / 41 |
  | 2 local processes | 0.984 | 0.0010 | 0.0179 | 39 / 41 |
  | 2 Pis (pi2, pi3) against the Mac's file | 0.986 | 0.0015 | 0.0193 | 40 / 41 |
  | **the one-node engine itself**, embedding scaled by 1 + 1e-6 .. 1e-5 per element | 0.996, 1.03 | 0.0020, 0.0016 | 0.0176, 0.0199 | 37 / 41 |

  Not "KL ~0": a mean KL of 0.001 and logits up to 1.0 apart. The last row is the reason: perturbing the one-node
  engine's input by one part in a million gives the same spread, so the t6 model amplifies float rounding (the sum order
  of a split matvec is one; the 8-bit activations' rounding and the router's top-8 choice make it jump) that large, and
  the cluster is inside that noise. It does not prove that no slice is off by a little, only that
  nothing is off by more than that noise. The worst position (28: the one-node margin between its top two tokens is 0.27, the
  cluster's 0.06) is where the top-1 flips. Free-running greedy of 64 tokens: the 4-node cluster's text agrees with the
  one node's up to "... stored" (5 tokens), then picks another (the same text on the Mac and on the Pis); the 2-node Pi cluster's
  first 12 tokens are the one node's. Near ties in a 6-layer model whose perplexity is ~31000, not a measure of the split.
  The one-node path itself is unchanged by the refactor: the greedy hash of 64 tokens on the Mac is the same as the
  committed engine's (a9dc73b25d6fedfb), 134 against 136 tok/s.
- ✅ **Time, 4 Pis** (pi1 = rank 0, pi2..pi4 ranks 1..3, `pim-qwen4-cluster`, 4 threads, the model and the n-gram files on each node's SD
  card, `drop_caches` before each run, `vcgencmd get_throttled` 0x0 on every node before and after every run, the 25-token
  prompt and greedy decode):

  | | ms/token | tok/s |
  |---|---|---|
  | **one node** (9.3b, pi2) | 50.0 | 20.0 |
  | 2 nodes (pi2 + pi3), 256 tokens | 33.0 | 30.3 |
  | **4 nodes**, blocking sockets, 256 tokens (3 runs) | 23.3, 23.8, 23.8 | 43.0, 42.1, 42.0 |
  | 4 nodes, spinning, 128 tokens | 23.4 | 42.8 |
  | 4 nodes, spinning, 256 tokens (5 runs, three of them with 200 ms stalls, below) | 24.3-25.6 | 39.0-41.2 |
  | 4 nodes, 128 tokens: direct all-reduce / 3 threads / blocking | 24.1 / 25.8 / 24.9 | 41.6 / 38.8 / 40.1 |

  Per part on rank 0 (ms/token), the first 4-node run (32 tokens, spinning; the other ranks are within 0.1-0.4 ms of it; in
  the longer runs the mixers' elementwise part settled at 1.2-1.5 ms and rank 0's PLE wait at 0.2-0.5):

  | part | ms | one node (9.3b) |
  |---|---|---|
  | head (a quarter of the vocabulary) | 5.88 | 23.3 |
  | stream mixers, products + elementwise (13 mixers, replicated) | 3.24 + 2.27 | 3.0 + 0.9 (12 mixers) |
  | DeltaNet, products + conv/state | 2.33 + 0.58 | 9.5 + 2.6 |
  | experts, router + shared, attention | 1.95, 0.40, 0.36 | 5.9, 0.9 (with the router), 1.75 |
  | PLE compute + n-gram wait, embedding and residuals | 0.13 + 0.17, 0.33 | 1.1 + 0.8 |
  | **syncs, waiting** | **5.91** | |
  | **token in the engine** | **23.54** (23.9 by the clock) | 50.1 |

  Blocking, 256 tokens: the syncs cost 1.94 ms after the DeltaNet/attention out-projections, 2.66 after the experts and 1.21
  for the PLE all-reduce and the logits gather (5.8 in all). The 13 all-reduces a token took 427 us on average (p50 348, p99
  1290, max 1860 us) against 233 us in the benchmark's loop; the broadcast of rank 0's token 43 us.
  - 2.1x over one node, not 4x: what does not shrink is the replicated mixers (4.7-5.5 ms, 20%) and the syncs (5.8 ms, a quarter
    of the token). The parts that split (head, DeltaNet, experts) are at their share of the one-node time.
  - The 7.2 arithmetic, from the one-node table, gives 17.0 ms of compute for this model (measured 16.8 with the mixers at 4.7) and
    3.5 ms of syncs (measured 7.0 with the broadcast and gather): in the engine an all-reduce costs ~0.2 ms more than in the loop,
    which is the wait for the slowest node (the busiest node's experts: 3.16 of 8 chosen, not 2) and rank 0's head start on the
    others. That is why the 40-layer estimate in 7.2 uses 0.43 ms a sync. The experts' sync costs 2.7 ms against 1.9 for
    the DeltaNet's, for the same 8 KB.
- ✅ **Things that went wrong, plainly.**
  - **pi1 dropped out of the cluster three times; its power supply was the cause.** Twice it rebooted by itself (uptime of one
    minute afterwards, nothing in its journal, the SSH session simply gone): during a `--topk 0` 256-token run (rank 0
    gathering 750 KB a token), and once again about six minutes after it came back. The third time it stopped answering ping and
    SSH at ~23:22 and had not come back 10 minutes later. No throttling flag was ever set on it (a reboot clears them, so that
    says little). **Fixed on 2026-12-09 by replacing its power supply.** On the old supply it reproduced within 2 s under 4-thread
    compute plus O_DIRECT SD reads; on the new one it passes the same 140 s test and a 4-Pi 256-token run at 42.4 tok/s. The
    third "drop-out" at ~23:22 was that deliberate stress test, not a new failure. After a reboot its Kubernetes control plane
    (kube-apiserver, etcd) started again by itself; the one 4-node run measured while that was starting took 95 ms a token with
    rank 0's own matvecs 10x slow, and is not counted. Those services were left alone. pi2, pi3 and pi4 never rebooted and never
    throttled (0x0 throughout, 12 h up).
  - **200 ms stalls with spinning sockets**, in the runs before pi1's first reboot: 2-3 tokens of every 256 had rank 0
    wait 204-208 ms in the logits gather (nothing in `TCPTimeouts`: not a retransmission timeout), 2.6 ms a token on
    average, so those runs were 25.5 ms, not 23.4. Blocking sockets had none in 5 runs. Cause not found; pi1's TCP counters from before
    this work (953 timeouts and 248 SYN retransmits since boot, against 0-1 on the others) may have come from the same failing supply (not checked). The default is blocking. Spinning also had all-reduce hiccups of 10-25 ms that blocking did not.
  - The Mac lost its route to the 192.168.2.x network for a few minutes (SSH timeouts to pi1, pi2 and pi3 at once, pi4 answering
    pings in 30-40 ms): a hang of the tools run over SSH, nothing on pi2..pi4 rebooted.
- Not done (the full model: see 9.5): the 3-node variant (16 key heads and 32 value heads do not
  divide by 3); splitting the mixers (7.2 says no gain); fp16 partial sums; a faster sync (the wait for the slowest node is half of it).

**9.5 The full model on four Pis, then chat and serving.** Written 2026-12-10. pi1 first stopped answering during the
load of its 3.5 GB while its Kubernetes control plane was running (4 GB machine, -20 MiB short); with Kubernetes stopped on
every Pi the 4-Pi runs below were measured. Rows marked *mixed* ran rank 0 on the Mac (192.168.2.1) with ranks 1-3 on pi2-pi4,
before pi1 was back.
- ✅ **Four Pis, measured** (ranks 0-3 on pi1-pi4, node files, Kubernetes stopped on all four):
  - **Correctness**: `--compare` on the same 270 positions: max diff 5.62, mean KL 0.0447, max KL 0.851, greedy agrees at
    **245 / 270**, the same as the 4 Mac processes (0.0443, 245 / 270).
  - **Speed**: 256 tokens greedy, **102.6 ms/token, 9.74 tok/s** (load 39 s a node). Rank 0's parts: stream mixers 20.0 + 5.5,
    DeltaNet 13.5 + 3.4, experts 12.3, head 5.8, attention 3.7, router + shared 2.6, the rest 1.1: ~68 ms of compute; syncs
    34.3 ms (81 all-reduces at 418 us mean, p50 348, p99 1019; a handful of 10-20 ms outliers). Against the ~35-40 ms floor,
    compute is ~1.8x it and syncs are a third of the token.
  - **Chat** (`pim-serve` on pi1, streaming, thinking off, temperature 0.7): 9.0-9.3 tok/s while streaming, first token after
    2.3-3.3 s on 30-140-token prompts with the earlier turns reused. Recorded: `demo/qwen4-4pi-chat.mp4` (`vhs demo/chat.tape`).
  - **Memory**: RSS 3.38-3.47 GB a rank. Swap on the Pis is **zram** (compressed RAM): with Kubernetes running alongside
    (kubelet, containerd and its pods, ~150-200 MB on a worker, ~600 MB on pi1's control plane) the weights are pushed into
    zram and decode falls to ~6 tok/s. Kubernetes has to be stopped (not disabled: every reboot starts it again).
  - **Resets**: on 2026-12-10 at ~09:16 all four Pis rebooted at the same moment (a power event for the whole cluster, not
    pi1). pi4 shows the sticky under-voltage flag (0x50000) after full-load runs; pi1 on its new supply did not set it.
- ✅ **Per-node model files.** `pim-convert <checkpoint> models/qwen4-mixA.pim --dtype q4 --layers 0,..,39 --experts-plan
  plans/mix-both-searched.plan` (13.6 GB, 6 min on the Mac) makes the whole model once (`--layers` with all 40 only drops the n-gram
  table, the MTP head and the vision encoder). `pim-slice <that> <prefix>` (`tools/pim-slice.cpp`) writes
  `<prefix>-node0..3.pim`, 3.800 GB each (40 s for the four): that node's slices of the split tensors, the replicated tensors and its
  own 2560 experts (3.000 GB), under the same names, plus an embedded `pim-node.json` {rank, nodes}. `src/qwen4_slice.*` is the one
  table of what a node holds (`Qwen4Slicer`), used by the converter and by the engine, which now loads a node file as it is,
  read O_DIRECT into memory like the one-node path, or still cuts the whole model's slices out of a mapped file. Tests: slices
  partition every split tensor over 1, 2 and 4 nodes; a q4/q8 matrix cut by rows and columns dequantizes to the same
  block; low-bit matrices cut by rows only. **Checked (Mac, loopback, t6 model): logits of the node files are bit-identical
  (`cmp`) to the cut-in-process cluster.**
- **Memory per node** (*measured*, Mac RSS of a rank, and on the Pis): weights 3.514 GB (3351 MiB) resident, RSS 3349-3388 MiB on
  pi2-pi4 after loading (rank 0 on the Mac 3461). Available before: pi1 3361 MiB, pi2 3578, pi3 3690, pi4 3705. So it fits
  on pi2-pi4 with 150-300 MiB to spare, and on pi1 only by swapping out idle control-plane pages (marginal: -20 MiB); pi2-pi4 swapped
  1-32 MiB during the runs. pi1 is the weakest fit and the node that went down.
- **Correctness** (full model, 270 positions: a 230-token prompt and 40 greedy tokens; reference = the one-node engine on the Mac
  with the same node-free file; mean KL / max KL / greedy agreement, as 9.4):

  | candidate | max diff | mean KL | max KL | argmax agrees |
  |---|---|---|---|---|
  | 4 processes on the Mac (loopback), node files | 5.74 | 0.0443 | 1.54 | 245 / 270 |
  | *mixed*: Mac rank 0 + pi2, pi3, pi4 | 5.38 | 0.0459 | 1.65 | 246 / 270 |
  | **the one-node engine itself**, embedding scaled by 1e-6 | 5.63 | 0.0485 | 1.17 | 249 / 270 |
  | the same, 1e-5 | 5.47 | 0.0465 | 0.64 | 237 / 270 |

  Same finding as 9.4, with 40 layers: the cluster is inside the amplification noise of a part-per-million nudge to the
  one-node engine (routing flips, int8 activations), so this shows nothing is off by more than that, not that no slice is
  off by a little. The 4-Pi `--compare` is not done.
- **Quality of the 2-bit mix against bf16** (`pim-quality`, bf16 checkpoint + bf16 table as the reference, the engine on the
  converted file (q4 matrices, mix A experts, q4 table, int8 activations: exactly what the Pis run) as candidate, the three
  held-out texts of 9.2b regenerated from `tools/route-corpus.py` at 842cff2, same token counts; *measured, Mac*):

  | text | tokens | mean KL | max KL | top-1 | ppl (bf16 ppl) | 9.2b: mix A experts only, KL / top-1 |
  |---|---|---|---|---|---|---|
  | prose | 436 | 0.227 | 2.76 | 74.5% | 11.67 (10.55) | 0.136 / 82.8% |
  | code | 404 | 0.181 | 5.03 | 88.9% | 2.73 (2.46) | 0.092 / 93.6% |
  | chat mix | 289 | 1.538 | 18.5 | 65.7% | 189.0 (456.0) | 1.138 / 68.5% |
  | **all 1129** | | **0.546** | | **77.4%** | | 0.377 / 83.0% |

  The deployed stack (everything quantized and the int8 activations) costs 0.546 against the experts' 0.377 alone: the q4
  matrices, q4 table and int8 activations add 0.17. By the plan's reference points (Unsloth IQ2_XS: 0.16, 85%) this is
  worse, on texts that include an odd fixture chat that dominates the mean; prose and code are 0.18-0.23. Not
  improved here; the levers are in 9.2's list (importance-weighted scales, q8 for the sensitive matrices).
- **Speed** (*mixed*, 256 tokens greedy, 4 threads, `drop_caches` first, pi2-pi4 `throttled` 0x0 before): **117.4 ms/token, 8.5 tok/s**
  (a first run, with the Mac busy with the quality job: 149 ms). The Pis' parts, per token (identical on the three within 0.5 ms):
  stream mixers 21.5 + 6.6 (replicated: 81 mixers a token), DeltaNet 14.3 + 3.6, attention 3.9, router + shared 2.7, experts
  11.6-12.1, head 5.8, the rest 1: **about 71 ms of compute**; syncs 46 ms (81 all-reduces a token at 563 us mean, p50 510, p99
  1130, against 427 us on four Pis in 9.4; the gather 0.03 ms on them, 5.6 ms on rank 0 for 64 candidates a node). Rank 0, on
  the Mac, computes in 8 ms and waits 100 ms. Against the floor: the weights a Pi reads a token are ~0.45 GB
  (3 GB of experts but only 3-4 of 8 chosen ones, mixers 0.2 GB, DeltaNet, head 72 MB): 35-40 ms at 12 GB/s. Measured compute is 71 ms,
  twice that. The replicated mixers are the largest single part (28 ms, 24%: they read 5 MB a layer on every node
  and nothing shrinks them), then the DeltaNet and experts. 9.4's estimate of ~110 ms (~9 tok/s) is about right (117 ms
  here, with the Mac in the ring); a 4-Pi figure is not measured. pi4 set the under-voltage/throttled flag (0x50000; dmesg:
  "Undervoltage detected" once) under this load: its supply sags at full memory-bandwidth load with 3.4 GB resident.
  Splitting the mixers (said no gain in 7.2 with 12 of them) now looks worth redoing: 28 ms of 117.
- ✅ **Chat format.** `ChatFormat::Qwen4` in `src/chat.cpp`, from `tokenizer-compat/chat_template.jinja`: always-present
  "Reasoning effort" system turn (enable_thinking / reasoning_effort), tools block, thinking tags on every assistant turn,
  tool results sorted into call order, generation prompt with `<think>` (or `<think></think>` with thinking off).
  `tests/data/qwen4-chat.json` (`tools/gen-qwen4-chat-fixtures.py`, HF 5.26.0): **259 conversations render to identical text and
  identical token ids** (`apply_chat_template(tokenize=True)` against our tokenizer on the rendered text); the 7 HF refuses we refuse.
  Deviation: tool-call arguments given as JSON text are parsed (HF raises). Reply parsing is LFM3's (same
  `<tool_call>` syntax); Qwen4's response template is stricter in detail (`<think>` then `</think>` without whitespace
  skipping) and its parse fixtures are generated but not compared.
- ✅ **Cluster serving.** `ClusterFlags` (`src/cli.hpp`: `--peers --rank --ngram --placement --spin`, `%d` in the model path = the rank)
  in `pim-chat` and `pim-serve`: rank 0 chats or serves, ranks 1-3 `follow()` and exit when it does. Checkpoints in a
  cluster: each node keeps its own slice's state (`kCheckpoint`/`kRestore` commands); a follow-up turn that reuses the engine's
  work gives the same greedy reply as a cold prefill (checked, t6, 4 local processes). **Sampling is exact**: rank 0 sees only the
  64 best logits a node sends (-inf elsewhere) when `Sampler::logitsNeeded()` says that decides the draw (greedy, top-k up to 60,
  as in Qwen4's generation_config: top_k 20, top_p 0.95); otherwise (repetition penalty, top-p without top-k, JSON grammar)
  every logit is gathered (+~5 ms a token). Unit test: draws from truncated logits equal draws from all, 600 cases; one caveat:
  a tie at exactly the k-th logit may differ.
- **A chat** (*mixed*: Mac rank 0 + pi2-pi4, full model, `pim-serve`, thinking off then on; the model's own words):
  ```
  USER: Hi! Who are you, in one sentence?
  ASSISTANT: I'm Qwen, a large language model developed by Alibaba Group, designed to help with reasoning, analysis, and conversation. How can I assist you today?   [32 generated, 33-token prompt]
  USER: What is the capital of Italy, and what is 17 times 23?
  ASSISTANT: The capital of Italy is Rome, and 17 times 23 equals 391.   [95-token prompt, 65 reused, 8.4 tok/s]
  USER: Now write a haiku about Raspberry Pi.
  ASSISTANT: Small board, vast potential / Hands solder code into being / A world wakes in silicon   [137 prompt, 116 reused]
  USER (thinking on): Is 91 prime? Answer briefly.
  THINKING: 91 = 7 × 13, so it's not prime.   ANSWER: No. 91 = 7 × 13, so it's composite.
  ```
- **Not done:** deleting the 6-layer model and the redundant files on the Pis
  (pi2's node0 and pi3's node3 n-gram copies were deleted; the 6-layer `.pim` is still on every Pi, as the full model has not
  run on four Pis when this was written; it can go now); tool-call fixtures for reply parsing; streaming checked only on t6.

Exit: Qwen4-35B-A3B on four Pis with HF-identical tokenization and chat format, the 2-bit quality measured
against bf16, and decode speed measured against its floor. (Done: 9.74 tok/s on four Pis against a ~35-40 ms floor; quality 0.546 mean KL, 77.4% top-1 against bf16.)

## Open questions

- Why does bandwidth drop with threads (DRAM bank/page conflicts between streams)? Worth trying: fewer
  decode threads, or threads walking the same region in interleaved small chunks.
- q4 loses ~0.2 nats of KL on a chat. Same-bytes ways to cut it: scales weighted by activation statistics
  (llama.cpp's imatrix idea), or q8 for the few most sensitive matrices (measure per-tensor sensitivity first).
  An offset per block (q4_1) costs 11% more bytes, so 11% of decode speed.
- The pool has 4 threads for prefill; the 4th spinning through decode steps it skips costs ~1% of decode
  (11.65 vs 11.8 tok/s on pi2). Workers outside a step's thread count could sleep instead.
- Prefill attention is 7% at 350 tokens and grows with the context: batch the scores (q·K for a tile of
  tokens) once long prompts matter.
- Chat template: a small Jinja subset, or LFM3's format written by hand and verified against HF?
