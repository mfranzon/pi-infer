# Writes the tokenizer test fixtures: texts with the pre-tokenizer pieces, ids and decoded text that
# Hugging Face `tokenizers` produces for them. Checked by `pim-tokenize <tokenizer.json> --check`.
#
#   uv run --with tokenizers python -I tools/gen-tokenizer-fixtures.py <hf-model-folder> > tests/data/lfm3-tokenizer.json
#
# Texts: hand-picked edge cases, the model folder's own text files in chunks, and random strings
# mixing many scripts, whitespace kinds, contractions, added tokens and arbitrary code points.

import json
import os
import random
import sys

from tokenizers import Tokenizer

folder = sys.argv[1]
tok = Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
added = [t.content for t in tok.get_added_tokens_decoder().values()]

HAND = [
    "",
    "Hello world",
    "Hello, world! How's it going? I'm fine, they're here, we've done it, you'll see, he'd go.",
    "'s 'S 'ſ 're 'RE 'Re 've 'VE 'll 'LL 'lL 'd 'D 'm 'M 't 'T 'x 'sup 'ſup",
    " 'Sup  'll\t'd\n'm",
    "don't DON'T Don’t",
    "   leading spaces",
    "trailing spaces   ",
    "a  b   c    d",
    "line\nbreak",
    "two\n\nbreaks",
    "crlf\r\nline\r\n\r\n",
    " \n \n  x",
    "\t\ttabs\tand nbsp　ideographic space",
    " line separator para",
    "numbers 1 12 123 1234 12345 3.14159 1,000,000 0x1F",
    "٠١٢٣٤٥٦٧٨٩ ０１２３ ²³ ⅫⅩ ½",
    "!!! ??? ... --- *** ### $$$ ((())) {[]}",
    " !x\n!\n\n",
    "print('hello')\nfor i in range(10):\n    x += i  # comment\n",
    "int main(int argc, char **argv) {\n\treturn 0;\n}\n",
    "Héllo wörld, ça va? Ñandú. Ægir. Œuvre. straße",
    "Привет, как дела? Γειά σου κόσμε. Բարեւ. გამარჯობა.",
    "مرحبا بالعالم. שלום עולם.",
    "नमस्ते दुनिया। สวัสดีชาวโลก",
    "你好，世界！今天天气很好。日本語のテキスト、カタカナ。한국어 텍스트",
    "emoji 😀😃 👍🏽 👨‍👩‍👧‍👦 🇮🇹 ❤️ ✅",
    "combining: é ä कि ñ",
    "zero​width‍joiner﻿bom",
    "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\nHi!<|im_end|>",
    "<|startoftext|><|im_start|>system\nYou are helpful.<|im_end|>",
    "<|im_start <|im_sta|> <|im_end|><|im_end|>x<think>y</think>",
    "text<|endoftext|>more text",
    "a" * 300,
    " " * 300 + "x",
    "\n" * 50,
    "ab" * 200,
    "😀" * 40,
    "1" * 40,
]

FRAGMENTS = [
    "the", " the", "The", " and", "hello", " world", "token", "izer", " inference",
    "'s", "'S", "'t", "'re", "'ve", "'ll", "'d", "'m", "'ſ", "'x", "’s",
    " ", "  ", "   ", "\t", "\n", "\n\n", "\r\n", "\r", " ", "　", " ", "\x0b", "\x0c", "\x85",
    "0", "7", "42", "123", "2026", "3.14", "1e-5", "٣", "４", "²", "Ⅻ",
    ".", ",", "!", "?", "...", "-", "--", "(", ")", "{", "}", "[", "]", "\"", "'", "`", "#", "$", "%", "&",
    "*", "+", "=", "/", "\\", "|", "<", ">", "@", "^", "_", "~", ";", ":",
    "café", "naïve", "Straße", "ÉCOLE", "Привет", "мир", "Γεια", "שלום", "مرحبا", "नमस्ते", "สวัสดี",
    "你好", "世界", "日本語", "カタカナ", "한국어", "😀", "👍🏽", "👨‍👩‍👧", "🇮🇹", "❤️",
    "é", "̈", "​", "‍", "﻿",
] + added + ["<|im_", "<think", "|>", "</"]


def random_text(rng):
    parts = []
    for _ in range(rng.randint(1, 25)):
        r = rng.random()
        if r < 0.85:
            parts.append(rng.choice(FRAGMENTS))
        elif r < 0.95:
            parts.append(chr(rng.randint(0x20, 0x2FFF)))
        else:
            cp = rng.randint(0, 0x10FFFF)
            parts.append(chr(cp if not 0xD800 <= cp < 0xE000 else 0xE000))
    return "".join(parts)


def file_chunks():
    for name in sorted(os.listdir(folder)):
        if not name.endswith((".json", ".jinja", ".py", ".md", ".txt")) or name == "tokenizer.json":
            continue
        with open(os.path.join(folder, name), encoding="utf-8") as f:
            text = f.read()
        for i in range(0, len(text), 3000):
            yield text[i : i + 3000]


def case(text):
    ids = tok.encode(text, add_special_tokens=True).ids
    entry = {"text": text, "ids": ids, "decoded": tok.decode(ids, skip_special_tokens=False)}
    if not any(a in text for a in added):
        offsets = [o for _, o in tok.pre_tokenizer.pre_tokenize_str(text)]
        entry["pieces"] = [len(text[a:b].encode("utf-8")) for a, b in offsets]
    return entry


rng = random.Random(20261129)
texts = HAND + list(file_chunks()) + [random_text(rng) for _ in range(3000)]
json.dump({"tokenizer": "LiquidAI/LFM3-1.7B", "cases": [case(t) for t in texts]}, sys.stdout, ensure_ascii=False)
sys.stdout.write("\n")
