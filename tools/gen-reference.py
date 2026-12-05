# Writes tests/data/<model>-reference.json: what Hugging Face transformers computes in float32 for a few
# prompts, for `pim-reference --check` to compare against. Needs 4 bytes per weight of RAM (~8 GB for LFM3,
# ~16 GB for Qwen3-4B), so it runs on the dev machine; the check runs wherever the model file fits.
# (modeling_lfm3.py needs transformers newer than the 5.12.1 in its config.json.)
#
#   uv run --with torch --with "transformers==5.20.1" python -I tools/gen-reference.py <hf-model-folder> \
#       LiquidAI/LFM3-1.7B > tests/data/lfm3-reference.json
#   uv run --with torch --with "transformers==5.20.1" python -I tools/gen-reference.py <hf-model-folder> \
#       Qwen/Qwen3-4B > tests/data/qwen3-reference.json
#
# Per prompt: the input ids (from HF's tokenizer), and at some positions the logits of the HF top-k
# tokens plus a fixed set of other tokens (some near the end of the vocabulary, which for Qwen are padding
# rows no tokenizer id reaches), and the log-sum-exp over the whole vocabulary. For the first
# prompt also a greedy continuation, and each layer's output at the last position (first values and
# RMS) to find where a mismatch starts.
#
# --ngram-table <qwen4-checkpoint-folder>: for a Qwen4 model without its n-gram table (tools/gen-qwen4-truncated.py),
# HF's embedding of the table is replaced by one that reads the rows it is asked for from that checkpoint's shards.
# Only the storage changes: the hash, and everything done with the rows, stay HF's.

import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

args = sys.argv[1:]
ngram_table = None
if "--ngram-table" in args:
    i = args.index("--ngram-table")
    ngram_table = Path(args[i + 1])
    del args[i : i + 2]
folder, name = args[0], args[1]
torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(folder, trust_remote_code=True)
model, loading = AutoModelForCausalLM.from_pretrained(
    folder, dtype=torch.float32, trust_remote_code=True, attn_implementation="eager", output_loading_info=True
)
# a weight HF did not find would be silently initialised at random
missing = set(loading["missing_keys"])
if ngram_table:
    missing = {k for k in missing if not k.endswith("ngram_embedding.weight")}
assert not missing and not loading["mismatched_keys"], loading
model.eval()
text_model = getattr(model.model, "language_model", model.model)  # Qwen4 nests the text model


class CheckpointRows(torch.nn.Module):
    """Qwen4's n-gram table, its rows read from the checkpoint's shards when asked for (82 GB as float32)."""

    def __init__(self, folder, layer):
        super().__init__()
        from safetensors import safe_open

        prefix = f"model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_"
        weight_map = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
        self.shards, self.files = [], {}
        while (key := f"{prefix}{len(self.shards)}.weight") in weight_map:
            file = weight_map[key]
            if file not in self.files:
                self.files[file] = safe_open(folder / file, framework="pt")
            self.shards.append(self.files[file].get_slice(key))
        assert self.shards, f"no n-gram table in {folder}"
        self.rows_per_shard = self.shards[0].get_shape()[0]
        self.register_buffer("weight", torch.empty(0), persistent=False)  # HF reads its device

    def forward(self, ids):
        rows = []
        for i in ids.reshape(-1).tolist():
            shard, row = divmod(i, self.rows_per_shard)
            rows.append(self.shards[shard][row : row + 1].float())
        return torch.cat(rows).reshape(*ids.shape, -1)


if ngram_table:
    real = json.loads((ngram_table / "config.json").read_text())["text_config"]
    ple_layer = real["ple_layer_ids"][0] - 1
    (embedding,) = [m for n, m in text_model.named_modules() if n.endswith("ple_embedding")]
    rows = CheckpointRows(ngram_table, ple_layer)
    # the hash buffers must be the checkpoint's, not the ones HF computed for the small stand-in table
    end = (embedding.ngram_heads_offsets[-1] + embedding.ngram_heads_vocab_sizes[-1]).item()
    assert len(rows.shards) * rows.rows_per_shard >= end > 1e8, end
    embedding.ngram_embedding = rows

LONG = (
    "The Raspberry Pi 5 is a single-board computer built around a Broadcom BCM2712, a quad-core Arm "
    "Cortex-A76 processor running at 2.4 GHz. Compared with its predecessor it roughly doubles or triples "
    "the CPU performance, adds a PCI Express 2.0 lane for fast storage, and brings a dedicated real-time "
    "clock, a power button and a new southbridge chip, the RP1, which handles most of the input and output. "
) * 4 + "In one sentence, what changed most between the two boards?"

PROMPTS = [
    tok.apply_chat_template([{"role": "user", "content": "What is the capital of Italy?"}], tokenize=False,
                            add_generation_prompt=True),
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    LONG,
]
# An end-of-text token inside the prompt: Qwen4's n-gram hash treats it and everything before it as cut off.
if getattr(model.config.get_text_config(), "ple_layer_ids", None):
    eos = model.config.get_text_config().eos_token_id
    eos = tok.convert_ids_to_tokens(eos[0] if isinstance(eos, list) else eos)
    PROMPTS.append(f"The first document ends here.{eos}A second one begins, and then{eos}{eos}x")
TOP_K = 16
VOCAB = model.config.get_text_config().vocab_size
FIXED_IDS = sorted({i for i in [0, 1, 2, 10, 100, 1000, 5000, 20000, 50000, 90000, len(tok) - 1, len(tok),
                                VOCAB - 1000, VOCAB - 1] if 0 <= i < VOCAB})
GREEDY_TOKENS = 12


def logits_entry(logits, pos):
    row = logits[pos]
    top = torch.topk(row, TOP_K)
    ids = top.indices.tolist() + [i for i in FIXED_IDS if i not in top.indices.tolist()]
    return {
        "pos": pos,
        "ids": ids,
        "logits": [row[i].item() for i in ids],
        "logsumexp": torch.logsumexp(row.double(), 0).item(),
    }


layer_outputs = []
hooks = [
    layer.register_forward_hook(lambda module, args, output: layer_outputs.append(output[0, -1].clone()))
    for layer in text_model.layers
]

cases = []
with torch.no_grad():
    for p, text in enumerate(PROMPTS):
        ids = tok(text, add_special_tokens=False)["input_ids"]
        layer_outputs.clear()
        logits = model(torch.tensor([ids])).logits[0]
        n = len(ids)
        positions = list(range(n)) if n <= 32 else sorted({0, 1, 2, 3, 100, 200, 254, 255, 256, 257, 300, n - 1} & set(range(n)))
        case = {"text": text, "ids": ids, "positions": [logits_entry(logits, i) for i in positions]}
        if p == 0:
            case["layers"] = [{"first": h[:8].tolist(), "rms": h.pow(2).mean().sqrt().item()} for h in layer_outputs]
            out = model.generate(torch.tensor([ids]), max_new_tokens=GREEDY_TOKENS, do_sample=False,
                                 repetition_penalty=1.0)
            case["greedy"] = out[0, n:].tolist()
        cases.append(case)
        print(f"prompt {p}: {n} tokens", file=sys.stderr)

for h in hooks:
    h.remove()
json.dump({"model": name, "dtype": "float32", "cases": cases}, sys.stdout)
sys.stdout.write("\n")
