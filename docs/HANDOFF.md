# Handoff: status and TODO (2026-11-30)

Everything up to step 6.6 (JSON replies) is committed on `main`.
All 58 tests pass on the Mac, pi2 and pi4 (also under ASan + UBSan on pi4). Milestones 1–5 and steps 6.1–6.6 are done; step-by-step results are in [PLAN.md](PLAN.md), usage in
[README.md](../README.md).

## Where things stand

**Speed on one Pi 5**, LFM3-1.7B in q4, measured on pi2 with dllama's own benchmark (`tools/bench.sh pi2`):

| | pi-infer | dllama (q40) |
|---|---|---|
| Prompt | **85.2 tok/s** | 10.96 |
| Generation | **11.61 tok/s** | 9.58 |

**Quality:** the q4 weights are about 4% better in KL divergence than dllama's q40. The engine matches the exact q4
reference closely (KL ~0.001 on text, ~0.0025 on a 605-token chat), with and without batching.

**What exists:**

| Tool | Does |
|---|---|
| `pim-convert` / `pim-inspect` | Convert safetensors to `.pim` (bf16, q8, q4) and verify |
| `pim-run` | One prompt; `--chat`, sampling flags, `--steps` for dllama-style benchmarks |
| `pim-chat` | Interactive multi-turn chat, streaming, reuses earlier work |
| `pim-serve` | OpenAI-compatible API on port 9990; Local Office accepts it (chat, stream, thinking off, json_schema); tool calls; JSON replies enforced |
| `pim-quality` | KL / top-1 / perplexity against the reference; `engine:` and `prefill:` modes |
| `pim-bench` | Machine limits; `--products` times just the kernels |

**Key source files:**
- `src/kernels.*`: q4/q8 kernels for decode and for batched prefill
- `src/lfm3_engine.*`: the fast forward pass, prefill batches of 64, checkpoints
- `src/sampler.*`: sampling, matching HF
- `src/chat.*`: chat template (tools included) and reply / tool-call parsing, matching HF
- `src/chat_session.*`: multi-turn reuse, JSON-constrained answers
- `src/json_grammar.*`: JSON schema → byte-level matcher for constrained decoding
- `src/http.*`, `src/openai_api.*`: the API server

## Machines

- **pi2** has `~/pi-infer` and the q4 model, and never throttles. Use it for speed numbers.
- **pi4** is the main working copy and also has the bf16 model. Its power supply sags under 4-core load
  (`throttled=0x50005`), so its prompt speed drops to 66 tok/s.
- **pi1** browns out on its shared charger.
- Sync and build with `rsync -a --exclude build --exclude models --exclude .git ./ piN:pi-infer/`, then `make -j4`.
  The Mac's models are in `models/` (gitignored); the HF source is `../pi-engine/models/lfm3-1.7b`.
- Run every step's checks on a Pi as well as the Mac. TSan doesn't work on either machine, and ASan works only on
  the Pi.

## TODO, in priority order

1. **Local Office's agent loop against pim-serve.** Tool calling is checked with the `openai` client (plain and
   streamed); Local Office's own agent loop hasn't been run against it yet.
2. **`stop` strings** are ignored in the API; implementing them means holding back partial matches while streaming.
3. **Fix the supplies.** pi4 and pi1 need their own 27 W (5.1 V / 5 A) supplies before 4-core prefill or a multi-Pi
   setup.
4. **Milestone 7, several Pis.** Measure the links first (TCP/UDP round trips with 4–16 KB messages), model the 48
   synchronizations per token, then build the smallest version the model says wins.
5. **Smaller items from the plan's open questions:**
   - The 4th thread, there for prefill, costs about 1% of decode. It could sleep when unused.
   - Prefill attention is 7% of prompt time at 350 tokens and grows with context; batch the q·K products.
   - Better q4 at the same size: activation-weighted scales, or q8 for the most sensitive matrices.
   - Why memory bandwidth drops with more threads.
6. **Small follow-ups:**
   - Vision content is refused (image parts get a 400).
   - Continuing the assistant's last message is refused.
   - Only one request is served at a time.
   - `tool_choice: "required"` and JSON replies combined with tools could use the same matcher, as a grammar of
     `<tool_call>` regions or JSON.
   - A full-vocabulary grammar pass (rare) costs 5–18 ms on the Mac. A token trie would make it faster if it
     ever matters.

## Things to know before changing code

- **Thinking.** The chat template drops earlier turns' thinking. So a new turn usually differs from the engine's
  cache where the previous reply began, and `ChatSession` restores the checkpoint taken at the end of the last
  prompt.
- **Think tags.** The session never samples `<think>` or `</think>` where they can't belong. This departs on
  purpose from HF's sampling.
- **Top-p ties.** When tokens tie exactly at the top-p cutoff, HF's choice among them is unspecified; the test
  cases avoid those ties.
- **Sliding-window cache.** Each sliding layer keeps `window + batch − 1` slots. A unit test fails if that's
  reduced to `window`.
- **Tool calls.** Parsing follows HF `parse_response` exactly, including its quirk that content around calls
  keeps only the text after the last call. Streaming sends all the text, so the two can differ in that case.
  `tool_choice: "required"` isn't enforced; `src/json_grammar.hpp`'s approach could do it.
- **JSON replies.** Only the answer is constrained, not the thinking. Allowed tokens come from the sampler's
  own distribution restricted to them, which differs slightly from HF's "mask, then top-k/top-p" order. The
  whole-vocabulary mask is used only when none of the candidates is allowed.
- **Fixtures.** The `tools/gen-*.py` scripts regenerate the HF test cases with `uv` (commands are in the README).
  The chat one reads the tokenizer from its files, so the model folder's custom code never runs.
- **Commits.** End with the Co-Authored-By and Claude-Session lines. So far, each step has been committed after
  the go-ahead for it.
