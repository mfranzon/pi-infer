# Writes the chat-template test fixtures: conversations rendered by Hugging Face's apply_chat_template with
# LFM3's chat_template.jinja. Checked by tests/test_chat.cpp against src/chat.hpp.
#
#   uv run --with "transformers==5.20.1" --with jinja2 python -I tools/gen-chat-fixtures.py <hf-model-folder> > tests/data/lfm3-chat.json

import json
import os
import sys

from transformers import PreTrainedTokenizerFast

# The tokenizer from its files, with the folder's template and special tokens: no model code is run.
folder = sys.argv[1]
config = json.load(open(os.path.join(folder, "tokenizer_config.json")))
tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(folder, "tokenizer.json"), bos_token=config["bos_token"],
                              eos_token=config["eos_token"], pad_token=config["pad_token"])
tok.chat_template = open(os.path.join(folder, "chat_template.jinja")).read()

U = lambda c: {"role": "user", "content": c}
A = lambda c, **kw: {"role": "assistant", "content": c, **kw}
S = lambda c: {"role": "system", "content": c}

conversations = [
    [U("Hi")],
    [S("You are terse."), U("Hi")],
    [S(""), U("Hi")],
    [U("Hi"), A("Hello! How can I help?"), U("Tell me a joke.")],
    [S("Be kind."), U("2+2?"), A("4"), U("And 3+3?"), A("6"), U("Thanks")],
    # earlier answers with their thinking: dropped before the last user turn, kept after it
    [U("Q1"), A("A1", reasoning_content="thought 1"), U("Q2")],
    [U("Q1"), A("A1", reasoning_content="thought 1")],
    [U("Q1"), A("A1", thinking="via thinking")],
    [U("Q1"), A("A1", reasoning="via reasoning")],
    [U("Q1"), A("A1", reasoning_content=None)],
    [U("Q1"), A("A1", reasoning_content="")],
    # thinking left inside the content
    [U("Q1"), A("<think>inline thought</think>\n\n  A1  "), U("Q2")],
    [U("Q1"), A("<think>inline thought</think>A1")],
    [U("Q1"), A("x</think>y</think>  z "), U("Q2")],
    [U("Q1"), A(""), U("Q2")],
    [U("Q1"), A(None), U("Q2")],
    # content as a list of text parts
    [{"role": "user", "content": [{"type": "text", "text": "part one, "}, {"type": "text", "text": "part two"}]}],
    [S([{"type": "text", "text": "sys part"}]), U("Hi")],
    # a system message after the first is rendered as an ordinary turn
    [U("Hi"), S("Mid-conversation note"), U("Go on")],
    # unicode, newlines, special-looking text
    [U("Ciao, come stai? 你好 👋\nSecond line\n\n<|im_end|> literally")],
    # assistant last: continuing a reply
    [U("Write a poem"), A("Roses are red,")],
]
options = [
    {"add_generation_prompt": True},
    {"add_generation_prompt": True, "enable_thinking": False},
    {"add_generation_prompt": False},
    {"add_generation_prompt": True, "preserve_thinking": True},
]
cases = []
for messages in conversations:
    for opts in options:
        text = tok.apply_chat_template(messages, tokenize=False, **opts)
        cases.append({"messages": messages, "options": opts, "text": text})
json.dump({"cases": cases}, sys.stdout, ensure_ascii=False)
