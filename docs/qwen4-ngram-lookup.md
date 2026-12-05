# Qwen4-35B-A3B: the n-gram (PLE) table lookup

Investigated 2026-12-04 for running Qwen4-35B-A3B on 4x Pi 5 (4 GB).

Sources checked against each other:
- transformers `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py` (`Qwen4MoeTextNGramEmbedding`, `Qwen4MoeTextPLELayer`)
- llama.cpp `src/models/qwen4exp.cpp` (`llm_graph_input_qwen4exp_ple::set_input`)
- The checkpoint's stored buffers (`model-00033-of-00033.safetensors`), read with HTTP range requests

Everything below is verified. The constants recomputed from the code (seed 1234) equal the stored buffers. A C++ version of the lookup matched a direct transcription of the PyTorch code on 300 positions with 19 EOS tokens.

## Shape

| | |
|---|---|
| Table | one `nn.Embedding(160_003_584, 128)`, BF16, 20.48B params, 40.96 GB |
| Stored as | 128 tensors `layers.1.ple.ple_embedding.ngram_embedding.shard_{k}.weight` of `[1_250_028, 128]`. They are joined along dim 0, so shard k = rows `[k*1250028, (k+1)*1250028)` |
| Heads | 16 = (ngram_size-1) x heads_per_ngram. Heads 0-7 are bigram, heads 8-15 trigram |
| Per token | **16 rows of 128 values**, one per head. Concatenated in head order, they give a 2048-value vector (`ple_embed_dim`) |
| Bytes per token | BF16 4 KiB, Q8_0 2.1 KiB, Q4_0/IQ4_NL 1.1 KiB |
| Head h's rows | its own region `[OFF[h], OFF[h]+P[h])` of about 10M rows. That is 2.56 GB per head in BF16, 0.72 GB in IQ4_NL |
| Used at | decoder layer index 1 (0-based; `ple_layer_ids: [2]` is 1-based), before that layer's attention hyper-connection |

## Hash

```
P[16]   = 10000019 10000079 10000103 10000121 10000139 10000141 10000169 10000189
          10000223 10000229 10000247 10000253 10000261 10000271 10000303 10000339
          (the first 16 primes above 10M - 1)
OFF[h]  = sum of P[0..h)          (OFF[15] = 150002747; total 160003086, padded to a multiple of 512)
MUL[3]  = 23703573157769 20109073645365 8052911324071   (splitmix64 of seed 1234, odd)
EOS     = 248044

c0 = current token, c1 = previous, c2 = two back
walking back from c1: a missing token or an EOS turns itself and everything older into EOS
   (the current token's own EOS does not cut its context)
bi  = c0*MUL0 ^ c1*MUL1             -> rows[h] = bi  % P[h] + OFF[h],  h = 0..7
tri = bi ^ c2*MUL2                  -> rows[h] = tri % P[h] + OFF[h],  h = 8..15
```

All values fit in uint64 without overflow, because `MUL[i] * vocab < 2^63`. In multimodal input, image and video positions hash as `image_token_id` 248056; the llama.cpp version does this.

```cpp
void ngram_rows(const int64_t hist[3], uint32_t rows[16]) {  // hist: current, prev, prev-prev; -1 = none
    int64_t c[3] = {hist[0], 0, 0};
    bool cut = false;
    for (int s = 1; s < 3; s++) {
        int64_t t = cut ? -1 : hist[s];
        cut = cut || t < 0 || t == EOS;
        c[s] = cut ? EOS : t;
    }
    uint64_t bi  = (uint64_t)c[0] * MUL[0] ^ (uint64_t)c[1] * MUL[1];
    uint64_t tri = bi ^ (uint64_t)c[2] * MUL[2];
    for (int h = 0; h < 8;  h++) rows[h] = (uint32_t)(bi  % P[h] + OFF[h]);
    for (int h = 8; h < 16; h++) rows[h] = (uint32_t)(tri % P[h] + OFF[h]);
}
```

State to carry between decode steps: the last 2 token ids.

## What the layer does with the 16 rows (`Qwen4MoeTextPLELayer`)

`hc = 4` residual streams of 2048 values each, so the hidden state is 8192 values.

```
e      = concat(rows)                         [2048]
key    = rmsnorm_per_stream(key_proj e)       [4 x 2048]   key_proj   8192x2048
value  = value_proj e                         [2048]       value_proj 2048x2048
query  = rmsnorm_per_stream(hidden)           [4 x 2048]
g_s    = <key_s, query_s> / sqrt(2048);  g_s = sign(g_s)*sqrt(max(|g_s|,1e-6))
gv     = sigmoid(g_s) * value  per stream     [8192]
out    = gv + silu(depthwise_conv1d(rmsnorm_per_stream(gv)))   kernel 4, dilation 3, no bias
hidden = hidden + out
```

- The convolution state is the last (4-1)*3 = 9 tokens x 8192 values.
- The dense weights here total about 21M params, which is small.

## What this means for the Pi cluster

- **The table never has to be in RAM.** Row ids depend only on token ids, so reads can start as soon as a token is sampled. They are needed only after layer 0 finishes.
- **The split across nodes falls out of the structure.** Node n owns heads 4n..4n+3. That is a contiguous 40M-row range: 10.2 GB BF16, 5.4 GB Q8_0, 2.9 GB IQ4_NL. Each node does **4 random reads per token**.
  - Each node then holds 512 of the 2048 values of `e`. It can compute its partial product against the matching input columns of `key_proj`/`value_proj` and fold it into an existing all-reduce, so this adds no extra network round trip.
- **Read pattern:** each row is under 256 B, so every read costs one 4 KiB page. Use `pread` from a thread or io_uring, not mmap, so the page cache does not push out the weights.
- **Expected latency:** NVMe is well under 1 ms. An A2 SD card takes about 1-4 ms for 4 parallel reads, which is about the same as one layer of compute.
- **Common pairs repeat.** A small RAM cache of recently used rows should absorb most reads; at 72 B per row, 64 MB holds about 900k rows.
- **Prefill costs 4 reads per prompt token per node.** A 2k-token prompt is 8k reads: under 1 s on NVMe, about 2-4 s on an SD card. Sorting reads by offset helps.
- **Quantization:** Unsloth measured IQ4_NL (KLD 0.0375 vs 0.0352 for BF16 with UD-Q4_K_XL). For our own format, Q4_0 per row (4 blocks of 32, 72 B) is the natural equivalent; Q8_0 is the safe choice if the SD card has room.

## In pi-infer

- The hash is `NGramHash::rows` (`src/qwen4.cpp`); the constants are read from the checkpoint's own buffers.
- The per-node files are `src/ngram_file.hpp`, written by `pim-convert --ngram`: 4 KiB pages, no row
  straddling two, so a lookup is one page read. Q4 is 2.93 GB per node.
