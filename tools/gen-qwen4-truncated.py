# Writes a truncated Qwen4-35B-A3B as a Hugging Face folder, for checking the f32 reference against HF
# transformers on real weights in what a 24 GB Mac holds (~15 GB as float32). Some of the real layers, renumbered:
# the default 0, 1, 3 gives two Gated DeltaNet layers (the PLE n-gram layer before index 1) and one attention
# layer, with the real embedding, final stream mixer and head. Weights stay bf16, as stored.
#
#   uv run --with torch --with safetensors --with numpy python -I tools/gen-qwen4-truncated.py \
#       <qwen4-checkpoint-folder> models/qwen4-truncated [--layers 0,1,3]
#
# The n-gram table (41 GB) is left out. config.json's ngram_vocab_size_base becomes small, so that HF builds a tiny
# embedding in its place; the hash constants are the checkpoint's own buffers, copied, and they are what HF uses.
# Then:
#   - gen-reference.py <out> ... --ngram-table <qwen4-checkpoint-folder> serves HF the real rows from the checkpoint;
#   - pim-reference <out> ... --ngram <the four bf16 node files of pim-convert --ngram> reads the same rows.
# The tokenizer comes from the checkpoint's tokenizer-compat/; no repository code is copied or run.

import json
import shutil
import sys
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

args = sys.argv[1:]
layers = [0, 1, 3]
if "--layers" in args:
    i = args.index("--layers")
    layers = [int(x) for x in args[i + 1].split(",")]
    del args[i : i + 2]
source, out = Path(args[0]), Path(args[1])

config = json.loads((source / "config.json").read_text())
text = config["text_config"]
ple = [i - 1 for i in text["ple_layer_ids"]]  # one-indexed
assert all(p in layers for p in ple), "keep the PLE layer"
types = [text["layer_types"][i] for i in layers]
text.update(
    num_hidden_layers=len(layers),
    layer_types=types,
    ple_layer_ids=[layers.index(p) + 1 for p in ple],
    mtp_num_hidden_layers=0,
    ngram_vocab_size_base=1000,  # a tiny embedding instead of the table; the real hash buffers are loaded
)
text.pop("mtp", None)

PREFIX = "model.language_model."
renumber = {f"{PREFIX}layers.{old}.": f"{PREFIX}layers.{new}." for new, old in enumerate(layers)}


def target(name):
    """The tensor's name in the truncated model, or None to leave it out."""
    if "ngram_embedding" in name or not (name.startswith(PREFIX) or name == "lm_head.weight"):
        return None  # the table, the vision encoder, the MTP head
    if not name.startswith(PREFIX + "layers."):
        return name
    for old, new in renumber.items():
        if name.startswith(old):
            return new + name[len(old) :]
    return None


weight_map = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
by_file = {}
for name, file in weight_map.items():
    if target(name):
        by_file.setdefault(file, []).append(name)
state = {}
for file, names in sorted(by_file.items()):
    with safe_open(source / file, framework="pt") as f:
        for name in names:
            state[target(name)] = f.get_tensor(name).contiguous()
out.mkdir(parents=True, exist_ok=True)
save_file(state, out / "model.safetensors", metadata={"format": "pt"})
(out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
for name in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]:
    shutil.copy(source / "tokenizer-compat" / name, out / name)
if (source / "generation_config.json").exists():
    shutil.copy(source / "generation_config.json", out / "generation_config.json")
print(f"wrote {out}: layers {layers} as {types}, {len(state)} tensors, "
      f"{sum(t.numel() for t in state.values()) / 1e9:.2f} G weights", file=sys.stderr)
