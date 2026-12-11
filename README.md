# pi-infer

An LLM inference engine written from scratch for a cluster of four Raspberry Pi 5 (4 GB) on gigabit Ethernet.
C++20, no dependencies. Only AArch64 (Pi 5's Cortex-A76; the Mac is used for development) and no compatibility
with any other engine or file format.



https://github.com/user-attachments/assets/27784d46-a5d8-46f2-a12e-3e95e7ac2f19



First model: LiquidAI LFM3-1.7B. `../pi-engine` (the distributed-llama fork) is the reference its logits are
checked against.

## Build

```sh
make          # tools in build/, tests in build/tests
make test
```

## Model files

A `.pim` file is one mmap-able file holding everything needed to run the model: the HF text files verbatim
(`config.json`, `tokenizer.json`, `chat_template.jinja`, ...), a tensor table, and every tensor 64-byte aligned
(layout in `src/model_file.hpp`). Matrices keep their HF names and shapes. The format has no compatibility
promise: when its version changes, convert again.

```sh
./build/pim-convert path/to/LFM3-1.7B models/lfm3-1.7b-bf16.pim            # --dtype bf16 (default) | f16 | f32
./build/pim-convert path/to/LFM3-1.7B models/lfm3-1.7b-q4.pim --dtype q4   # the engine's format
./build/pim-inspect models/lfm3-1.7b-bf16.pim --list --verify path/to/LFM3-1.7B
```

Quantized matrices (`q8`, `q4`, `src/quant.hpp`): blocks of 32 weights with an f16 scale, four rows interleaved
so one `sdot` lane computes four rows at once. `--head` gives the token embedding (the tied head) its own dtype.
`--verify` checks quantized tensors by their dequantization error.

To measure what a format costs in quality (`pim-quality`, the f32 reference forward pass run on each file in
lockstep: KL divergence, top-1 agreement, perplexity):

```sh
./build/pim-quality models/lfm3-1.7b-bf16.pim models/lfm3-1.7b-q4.pim \
    --text tests/data/bench-prompt.txt --chat tests/data/bench-prompt.txt --generate 256
```

`kernels:<file.pim>` as a candidate (and `pim-reference --kernels`) runs the quantized products through the
decode kernels (`src/kernels.hpp`: int8 activations, `sdot` over the packed rows) instead of dequantized weights.
`engine:<file.pim>` runs the fast engine a token at a time, `prefill:<file.pim>` runs it in batches wherever
the tokens are known in advance (the text, the chat's prompt).

## Tokenizer

Byte-level BPE read from the HF `tokenizer.json`, same ids as HF `tokenizers` (`src/tokenizer.hpp`). The split
regex is matched by hand, not by a regex engine; its Unicode classes (`src/unicode_tables.cpp`) and Qwen's NFC
normalizer (`src/nfc_tables.cpp`) are read out of HF `tokenizers` itself, so they follow its Unicode version.

```sh
./build/pim-tokenize models/lfm3-1.7b-bf16.pim "Hello, world"     # or a tokenizer.json
make check-tokenizer        # ~3000 texts against HF output; TOKENIZER=... to point elsewhere
make check-tokenizer TOKENIZER=models/qwen3-4b-q4.pim TOKENIZER_FIXTURES=tests/data/qwen3-tokenizer.json

# Regenerating (needs uv):
uv run --with tokenizers python -I tools/gen-unicode-tables.py path/to/tokenizer.json > src/unicode_tables.cpp
uv run --with tokenizers python -I tools/gen-nfc-tables.py > src/nfc_tables.cpp      # Qwen's NFC normalizer
uv run --with tokenizers python -I tools/gen-tokenizer-fixtures.py path/to/LFM3-1.7B LiquidAI/LFM3-1.7B > tests/data/lfm3-tokenizer.json
uv run --with tokenizers python -I tools/gen-tokenizer-fixtures.py path/to/Qwen3-4B Qwen/Qwen3-4B > tests/data/qwen3-tokenizer.json
```

## Reference forward pass

`src/lfm3.hpp`, `src/qwen3.hpp` (behind `ReferenceModel`, `src/model.hpp`): the model in plain f32, one token at
a time, weights widened from the `.pim` (bf16 → f32 is exact), double accumulation. It is the yardstick for the
fast kernels, not the engine: ~6 tokens/s for LFM3 on an M-series Mac.

```sh
./build/pim-reference models/lfm3-1.7b-bf16.pim $'<|startoftext|><|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n'
make check-reference        # 3 prompts (one past the 256 sliding window) against HF transformers f32
make check-reference MODEL=models/qwen3-4b-bf16.pim REFERENCE=tests/data/qwen3-reference.json

# Regenerating needs 4 bytes of RAM per weight, ~8 GB for LFM3 and ~16 GB for Qwen3-4B (the dev machine):
uv run --with torch --with "transformers==5.20.1" python -I tools/gen-reference.py path/to/LFM3-1.7B \
    LiquidAI/LFM3-1.7B > tests/data/lfm3-reference.json
uv run --with torch --with "transformers==5.20.1" python -I tools/gen-reference.py path/to/Qwen3-4B \
    Qwen/Qwen3-4B > tests/data/qwen3-reference.json
```

## Running

```sh
./build/pim-chat models/lfm3-1.7b-q4.pim    # interactive; --system TEXT --no-think --hide-thinking --max-tokens N
./build/pim-run models/lfm3-1.7b-q4.pim "Explain how a CPU cache works." --chat    # --system TEXT --no-think
#   --tokens N --threads N (decode) --prefill-threads N --batch N (prompt tokens per pass; 1: one at a time) --context N
```

The fast engine (`src/engine.hpp`; `src/lfm3_engine.hpp`, `src/qwen3_engine.hpp`, picked by the model's
`model_type`): q4 / q8 matrices through the kernels, f16 KV cache. `--context N` caps the positions; by default
it is fitted to the machine's memory (what the model file and 1 GB for the rest leave to the KV cache, at most
32768): ~5K positions for Qwen3-4B q4 on a 4 GB Pi 5 (144 KB per position). Sampling
(`src/sampler.hpp`, as HF generate() does it) defaults to the model's `generation_config.json`;
`--greedy`, `--temperature T`, `--top-k K`, `--top-p P`, `--repetition-penalty R`, `--seed S` override it. The prompt
is prefilled in batches (compute-bound, 4 threads), the answer decoded a token at a time (memory-bound, 3
threads). On a Pi 5: ~85 tok/s prompt, ~11.7 tok/s answer.

`--chat` renders LFM3's chat format (`src/chat.hpp`, written by hand from `chat_template.jinja`). The sampler,
the chat format (tools and tool turns included) and the parsing of replies into tool calls are checked against
transformers (`tests/data/sampler.json`, `tests/data/lfm3-chat.json`); regenerating:

```sh
uv run --with torch --with "transformers==5.20.1" python -I tools/gen-sampler-fixtures.py > tests/data/sampler.json
uv run --with "transformers==5.20.1" --with jinja2 python -I tools/gen-chat-fixtures.py path/to/LFM3-1.7B \
    > tests/data/lfm3-chat.json
```

```sh
tools/bench.sh pi2          # dllama's benchmark (pi-engine pi/bench.sh) on a Pi: sync, build, run, summary
```

## API

```sh
./build/pim-serve models/lfm3-1.7b-q4.pim          # http://127.0.0.1:9990/v1; --host 0.0.0.0 --port N --api-key KEY
curl -s localhost:9990/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Hi"}], "stream": true}'
```

OpenAI chat completions (`src/openai_api.hpp` lists what is read and what is ignored): plain or streamed, thinking
in `reasoning_content` (`--think-inline` for `<think>` in the content), `reasoning_effort: "none"` or
`chat_template_kwargs.enable_thinking: false` to switch it off. One request at a time; a request that extends the
previous conversation only prefills what is new. Tools: `tools` go into the system prompt as LFM3's template
writes them, and the reply's calls come back as `tool_calls` (one complete call per chunk when streamed, by
`index`), arguments typed by each tool's schema; send the results back as `tool` messages. JSON replies:
`response_format` `json_object` or `json_schema` is enforced while sampling (`src/json_grammar.hpp` lists the
schema keywords it checks), so the answer always parses; with `tools` it is only asked for in words.

## Qwen4-35B-A3B on four Pis

```sh
# once, on a machine with the bf16 checkpoint: one model file with every expert, then each node's own file
./build/pim-convert path/to/qwen4-35b-a3b models/qwen4-mixA.pim --dtype q4 --layers 0,1,..,39 --experts-plan plans/mix-both-searched.plan
./build/pim-convert path/to/qwen4-35b-a3b ngram/qwen4-q4 --ngram --dtype q4        # the n-gram table, a file per node
./build/pim-slice models/qwen4-mixA.pim models/q4mixA                              # models/q4mixA-node0..3.pim (3.8 GB each)
# on each node (same command line, only --rank differs; %d is the rank); rank 0 chats or serves, the others follow
PEERS=192.168.2.11:9900,192.168.2.12:9900,192.168.2.13:9900,192.168.2.14:9900
./build/pim-serve models/q4mixA-node%d.pim --ngram ~/qwen4/qwen4-q4 --peers $PEERS --rank 0 --host 0.0.0.0
./build/pim-chat  models/q4mixA-node%d.pim --ngram ~/qwen4/qwen4-q4 --peers $PEERS --rank 0
./build/pim-qwen4-cluster models/q4mixA-node%d.pim --ngram ~/qwen4/qwen4-q4 --peers $PEERS --rank 0 --tokens 256   # speed
```

`pim-chat` and `pim-serve` take Qwen4's own chat format (`src/chat.hpp`, `ChatFormat::Qwen4`, checked against HF
`apply_chat_template` in `tests/data/qwen4-chat.json`; regenerate with `tools/gen-qwen4-chat-fixtures.py`). Details and
numbers: [docs/PLAN.md](docs/PLAN.md) step 9.5.

## Machine limits

```sh
./build/pim-bench --model models/lfm3-1.7b-bf16.pim     # bandwidth, sdot throughput, thread wake-up; per-token floors
./build/pim-bench --model models/lfm3-1.7b-q4.pim --products   # only the decode and prefill kernels over the model
./build/pim-bench --experts q4,q2,q2k,q3k --threads 4   # Qwen4's expert formats, a token's worth of expert products
```

Pi 5 results and what they imply: [docs/PLAN.md](docs/PLAN.md#measured-limits-step-50-pim-bench-on-pi4).

## Milestones

Next steps and what they are measured against: [docs/PLAN.md](docs/PLAN.md).

1. ✅ Skeleton: Makefile, test runner
2. ✅ Model file: safetensors → `.pim` converter, mmap loader, byte-exact verify
3. ✅ Tokenizer: BPE from `tokenizer.json`, encode/decode identical to HF
4. ✅ Reference forward pass in f32, logits checked against pi-engine and HF transformers
5. ✅ Fast kernels: q4 weights, NEON `sdot`, thread pool; one Pi 5: 85 tok/s prompt, 11.6 tok/s answer
   (dllama q40: 11.0 / 9.6)
6. Sampling, CLI chat, HTTP API
7. Multiple Pis, designed from measurements of the 1 GbE links

## License

MIT, see [LICENSE](LICENSE).
