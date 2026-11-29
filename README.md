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

A `.pim` file is one mmap-able file: the model's HF `config.json` verbatim, a tensor table, and every tensor
64-byte aligned (layout in `src/model_file.hpp`). Matrices keep their HF names and shapes.

```sh
./build/pim-convert path/to/LFM3-1.7B models/lfm3-1.7b-bf16.pim            # --dtype bf16 (default) | f16 | f32
./build/pim-inspect models/lfm3-1.7b-bf16.pim --list --verify path/to/LFM3-1.7B
```

## Milestones

1. ✅ Skeleton: Makefile, test runner
2. ✅ Model file: safetensors → `.pim` converter, mmap loader, byte-exact verify
3. Tokenizer: BPE from `tokenizer.json`, encode/decode identical to HF
4. Reference forward pass in f32, logits checked against pi-engine and HF transformers
5. Fast kernels: quantized weights, NEON `sdot`, thread pool; tokens/s on one Pi vs dllama
6. Sampling, CLI chat, HTTP API
7. Multiple Pis, designed from measurements of the 1 GbE links
