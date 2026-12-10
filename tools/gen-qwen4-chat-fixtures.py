# Writes the Qwen4 chat-template test fixtures: conversations rendered by Hugging Face's apply_chat_template with
# Qwen4's chat_template.jinja (tokenizer-compat/), the token ids apply_chat_template(tokenize=True) gives for them, and
# replies parsed by its parse_response with the tokenizer config's response_template. Checked by tests/test_chat.cpp
# against src/chat.hpp (ChatFormat::Qwen4).
#
#   uv run --with "transformers==5.26.0" --with jinja2 python -I tools/gen-qwen4-chat-fixtures.py <hf-model-folder> > tests/data/qwen4-chat.json

import json
import os
import sys

from transformers import PreTrainedTokenizerFast

# The tokenizer from its files, with the folder's template: no model code is run.
folder = os.path.join(sys.argv[1], "tokenizer-compat")
config = json.load(open(os.path.join(folder, "tokenizer_config.json")))
tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(folder, "tokenizer.json"), eos_token=config["eos_token"], pad_token=config["pad_token"])
tok.chat_template = open(os.path.join(folder, "chat_template.jinja")).read()
tok.response_template = config["response_template"]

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
    {"add_generation_prompt": True, "enable_thinking": True},
    {"add_generation_prompt": False},
    {"add_generation_prompt": True, "preserve_thinking": False},
    {"add_generation_prompt": True, "reasoning_effort": "low"},
    {"add_generation_prompt": True, "enable_thinking": False, "preserve_thinking": False},
]
def render(messages, tools, opts):
    # a template that raises (an unsupported content part) is recorded as an error: renderChat must throw too
    try:
        text = tok.apply_chat_template(messages, tools=tools or None, tokenize=False, **opts)
        ids = tok.apply_chat_template(messages, tools=tools or None, tokenize=True, return_dict=False, **opts)
        return {"messages": messages, "options": opts, "text": text, "ids": list(ids)}
    except Exception as e:
        return {"messages": messages, "options": opts, "error": str(e)}

cases = []
for messages in conversations:
    for opts in options:
        cases.append(render(messages, None, opts))

# tools: OpenAI style and bare functions; numbers as Python writes them; deferred tools left out
weather = {"type": "function", "function": {"name": "get_weather", "description": "Weather in a city. Città, \"quoted\"\nnext line",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer", "minimum": 1, "maximum": 14},
                                                    "units": {"type": "string", "enum": ["c", "f"]}},
                   "required": ["city"]}}}
numbers = {"type": "function", "function": {"name": "numbers", "parameters": {"type": "object", "properties": {
    "x": {"type": "number", "default": 0.1, "minimum": -1e-07, "maximum": 1e16, "examples": [100.0, 2.5e+20, -0.0, 3, 1.5, 123456789.125, 1e-05, 0.0001]},
    "flag": {"type": "boolean", "default": False}, "none": {"type": "null"}, "nested": {"type": "object", "properties": {}}}}}}
bare = {"name": "bare_fn", "description": "no wrapper", "parameters": {}}
deferred = {"type": "function", "function": {"name": "later", "defer_loading": True, "parameters": {}}}
partly = {"type": "function", "defer_loading": False, "function": {"name": "kept", "defer_loading": False, "parameters": {}}}
all_tools = [weather, numbers, bare, deferred, partly]

call = lambda name, args, **kw: {"id": kw.get("id", "call_1"), "type": "function", "function": {"name": name, "arguments": args}}
T = lambda c, id="call_1": {"role": "tool", "tool_call_id": id, "content": c}
tool_conversations = [
    ([U("Weather in Rome?")], [weather]),
    ([S("You are a helper."), U("Weather in Rome?")], all_tools),
    ([S(""), U("Hi")], [weather]),
    ([U("Hi")], [deferred]),
    # an agent loop: call, result, answer; thinking kept after the last user turn
    ([U("Weather in Rome?"), A("", tool_calls=[call("get_weather", {"city": "Rome", "days": 3})]), T("Sunny, 25C")], [weather]),
    ([U("Weather in Rome?"), A("Let me check.", reasoning_content="Need the tool.", tool_calls=[call("get_weather", {"city": "Rome"})]),
      T("Sunny"), A("It is sunny."), U("Thanks")], [weather]),
    ([U("Q"), A(None, reasoning_content="think", tool_calls=[call("get_weather", {"city": "Rome"})]), T("Sunny")], [weather]),
    # every kind of argument value, two calls in one turn, no arguments
    ([U("Go"), A("", tool_calls=[call("numbers", {"x": 1.5, "flag": True, "none": None, "nested": {"a": [1, 2.0, "é"]}, "s": "multi\nline", "i": -7, "big": 1e20, "tiny": 1e-7}),
                                 call("bare_fn", {}, id="call_2"), {"function": {"name": "bare_fn"}}, {"name": "bare_fn", "arguments": {"k": "v"}}])], all_tools),
    # results: merged when consecutive with the same id, lists, mappings, empty, already wrapped
    ([U("Go"), A("", tool_calls=[call("bare_fn", {})]), T("part 1"), T("part 2"), T(""), T("last")], [bare]),
    ([U("Go"), A("", tool_calls=[call("bare_fn", {})]), T("a", "id1"), T("b", "id2")], [bare]),
    ([U("Go"), A("", tool_calls=[call("bare_fn", {})]), T([{"type": "text", "text": "x"}, {"type": "text", "text": "y"}, "z", {"k": 1}])], [bare]),
    ([U("Go"), A("", tool_calls=[call("bare_fn", {})]), T({"type": "text", "text": "one part"})], [bare]),
    ([U("Go"), A("", tool_calls=[call("bare_fn", {})]), T({"status": "ok", "n": 2})], [bare]),
    ([U("Go"), A("", tool_calls=[call("bare_fn", {})]), T(None), T(42, "id9")], [bare]),
    ([U("Go"), A("", tool_calls=[call("bare_fn", {})]), T("<tool_response>\nraw\n</tool_response>")], [bare]),
    ([U("Go"), A("", tool_calls=[call("bare_fn", {})]), T([{"type": "text", "text": "x"}]), T("y")], [bare]),
    # tool turns without tools offered
    ([U("Go"), A("ok", tool_calls=[call("bare_fn", {"a": "b"})]), T("done"), U("And now?")], []),
]
for messages, tools in tool_conversations:
    for opts in options:
        cases.append({**render(messages, tools, opts), "tools": tools})

# replies as the model writes them, parsed after the generation prompt (thinking on or off)
replies = [
    "<think>\nI should call the tool.</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>",
    "<think></think>Let me check.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nNew York\n</parameter>\n</function>\n</tool_call>",
    "<think></think><tool_call>\n<function=get_weather>\n<parameter=city>\nA\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=bare_fn>\n</function>\n</tool_call>",
    "<think></think>Before <tool_call>\n<function=bare_fn>\n</function>\n</tool_call> after",
    "<think></think>Just text, <tool_call> mentioned.",
    "<think></think>  An answer.  ",
    "<think>  thinking only  ",
    "<think></think>",
    # values: casts by schema, multi-line, a parameter-like text inside, untyped, cut off
    "<think></think><tool_call>\n<function=numbers>\n<parameter=x>\n2.50\n</parameter>\n<parameter=flag>\nTrue\n</parameter>\n<parameter=none>\nNone\n</parameter>\n<parameter=nested>\n{\"a\": [1, 2.0]}\n</parameter>\n<parameter=extra>\n5\n</parameter>\n</function>\n</tool_call>",
    "<think></think><tool_call>\n<function=numbers>\n<parameter=x>\n1e3\n</parameter>\n<parameter=flag>\nmaybe\n</parameter>\n<parameter=nested>\n[1]\n</parameter>\n</function>\n</tool_call>",
    "<think></think><tool_call>\n<function=get_weather>\n<parameter=days>\n4.0\n</parameter>\n<parameter=city>\nline 1\nline 2\n\n</parameter>\n<parameter=units>\n</parameter>\n</function>\n</tool_call>",
    "<think></think><tool_call>\n<function=get_weather>\n<parameter=city>\na</parameter> b\n</parameter>\n<parameter=days>\n 7 \n</parameter>\n</function>\n</tool_call>",
    "<think></think><tool_call>\n<function=get_weather>\n<parameter=city>Rome</parameter>\n<parameter=days>\nseven\n</parameter>\n<parameter=city>\nMilan\n</parameter>\n</function>\n</tool_call>",
    "<think></think><tool_call>\n<function=unknown_tool>\n<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>",
    "<think></think><tool_call>\n<function=get_weather>\n<parameter=city>\nRo",
    "<think></think><tool_call>  <function=bare_fn>\n<parameter=k>\n\n</parameter>\n</function></tool_call>\n\n",
    "<think>a</think>b<|im_end|>\n",
]
parses = []
for text in replies:
    for tools in ([weather, numbers, bare], []):
        parsed = tok.parse_response(text, prefix="<|im_start|>assistant\n", tools=tools or None)
        parses.append({"text": text, "tools": tools, "parsed": parsed})
json.dump({"cases": cases, "parses": parses}, sys.stdout, ensure_ascii=False)
