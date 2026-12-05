# Writes a tiny random Qwen4-35B-A3B lookalike as a Hugging Face folder (f32 safetensors), for checking the
# f32 reference against HF transformers with tools/gen-reference.py. Same architecture and the real vocabulary
# and tokenizer; small widths: 4 layers (3 Gated DeltaNet + 1 attention, the PLE n-gram layer before layer
# index 1), 8 experts with top-2 routing, 4 hyper-connection streams, a 16-head n-gram table of ~16k rows.
# Every weight is random, including the ones HF initialises to zero or one (norm offsets, the PLE conv).
#
#   uv run --with torch --with "transformers==5.26.0" python -I tools/gen-qwen4-tiny.py \
#       <qwen4-folder-with-config.json> <tokenizer-folder> models/qwen4-tiny
#
# <tokenizer-folder> holds tokenizer.json, tokenizer_config.json and chat_template.jinja (the checkpoint's
# tokenizer-compat/ folder); they are copied next to the weights, so no repository code is ever run.

import json
import math
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

source, tokenizer_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
config = json.loads((source / "config.json").read_text())
text = config["text_config"]
text.update(
    hidden_size=64,
    num_hidden_layers=4,
    layer_types=["linear_attention"] * 3 + ["full_attention"],
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    linear_num_key_heads=4,
    linear_num_value_heads=8,
    linear_key_head_dim=16,
    linear_value_head_dim=16,
    num_experts=8,
    num_experts_per_tok=2,
    moe_intermediate_size=32,
    shared_expert_intermediate_size=48,
    hc_lowrank=16,
    ple_embed_dim=64,
    ngram_vocab_size_base=1000,
    split_ngram_parts=4,
    indexer_n_heads=2,
    indexer_head_dim=16,
    mtp_num_hidden_layers=0,
)
text.pop("mtp", None)
# partial_rotary_factor 0.25 of head_dim 32 rotates 8 dims: 4 frequencies, split over the mrope sections
text["rope_parameters"]["mrope_section"] = [2, 1, 1]
config["vision_config"].update(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64)

torch.manual_seed(0)
model = Qwen4MoeForConditionalGeneration(Qwen4MoeConfig(**config)).float()
with torch.no_grad():
    for name, p in model.named_parameters():
        if name.endswith("A_log") or name.endswith("dt_bias"):
            continue  # HF's own init: decay rates in a sensible range
        if "embed" in name and p.dim() == 2:
            p.normal_(0, 1)
        elif "conv1d" in name:
            p.normal_(0, 0.5)
        elif p.dim() >= 2:
            p.normal_(0, 1 / math.sqrt(p.shape[-1]))
        else:
            p.normal_(0, 0.2)  # norm weights, used as (1 + w) or w

# The checkpoint's own layout, not save_pretrained's: experts fused into 3D tensors (gate_up_proj, down_proj),
# the n-gram table in split_ngram_parts shards joined along rows.
state = {}
for name, t in model.state_dict().items():
    if name.endswith("ngram_embedding.weight"):
        for k, part in enumerate(t.chunk(text["split_ngram_parts"], dim=0)):
            state[name.replace(".weight", f".shard_{k}.weight")] = part.contiguous()
    else:
        state[name] = t.contiguous()
out.mkdir(parents=True, exist_ok=True)
save_file(state, out / "model.safetensors", metadata={"format": "pt"})
model.config.save_pretrained(out)
for name in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]:
    shutil.copy(tokenizer_dir / name, out / name)
print(f"wrote {out}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M weights", file=sys.stderr)
