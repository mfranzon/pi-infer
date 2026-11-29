# pi-infer

An LLM inference engine written from scratch for a cluster of four Raspberry Pi 5 (4 GB) on gigabit Ethernet.
C++20, no dependencies. Only AArch64 (Pi 5's Cortex-A76; the Mac is used for development) and no compatibility
with any other engine or file format.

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

## Tokenizer

Byte-level BPE read from the HF `tokenizer.json`, same ids as HF `tokenizers` (`src/tokenizer.hpp`). The split
regex is matched by hand, not by a regex engine; its Unicode classes (`src/unicode_tables.cpp`) are read out of
HF `tokenizers` itself, so they follow its Unicode version.

```sh
./build/pim-tokenize models/lfm3-1.7b-bf16.pim "Hello, world"     # or a tokenizer.json
make check-tokenizer        # ~3000 texts against HF output; TOKENIZER=... to point elsewhere

# Regenerating (needs uv):
uv run --with tokenizers python -I tools/gen-unicode-tables.py path/to/tokenizer.json > src/unicode_tables.cpp
uv run --with tokenizers python -I tools/gen-tokenizer-fixtures.py path/to/LFM3-1.7B > tests/data/lfm3-tokenizer.json
```

## Reference forward pass

`src/lfm3.hpp`: LFM3 in plain f32, one token at a time, weights widened from the `.pim` (bf16 → f32 is exact),
double accumulation. It is the yardstick for the fast kernels, not the engine: ~6 tokens/s on an M-series Mac.

```sh
./build/pim-reference models/lfm3-1.7b-bf16.pim $'<|startoftext|><|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n'
make check-reference        # 3 prompts (one past the 256 sliding window) against HF transformers f32

# Regenerating needs ~8 GB of RAM (the dev machine, not a Pi):
uv run --with torch --with "transformers==5.20.1" python -I tools/gen-lfm3-reference.py path/to/LFM3-1.7B \
    > tests/data/lfm3-reference.json
```

## Running

```sh
./build/pim-run models/lfm3-1.7b-q4.pim "Explain how a CPU cache works." --chat    # --tokens N --threads N --context N
```

The fast engine (`src/lfm3_engine.hpp`): q4 / q8 matrices through the decode kernels, f16 KV cache, greedy.

## Machine limits

```sh
./build/pim-bench --model models/lfm3-1.7b-bf16.pim     # bandwidth, sdot throughput, thread wake-up; per-token floors
```

Pi 5 results and what they imply: [docs/PLAN.md](docs/PLAN.md#measured-limits-step-50-pim-bench-on-pi4).

## Milestones

Next steps and what they are measured against: [docs/PLAN.md](docs/PLAN.md).

1. ✅ Skeleton: Makefile, test runner
2. ✅ Model file: safetensors → `.pim` converter, mmap loader, byte-exact verify
3. ✅ Tokenizer: BPE from `tokenizer.json`, encode/decode identical to HF
4. ✅ Reference forward pass in f32, logits checked against pi-engine and HF transformers
5. Fast kernels: quantized weights, NEON `sdot`, thread pool; tokens/s on one Pi vs dllama
6. Sampling, CLI chat, HTTP API
7. Multiple Pis, designed from measurements of the 1 GbE links
