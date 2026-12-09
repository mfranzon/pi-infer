#!/usr/bin/env python3
"""Writes the texts of the router log (docs/PLAN.md step 9.2b) into a folder: 10 train-* and 3 held-* texts of
1.1-1.9 kB from this repository's docs, sources and test fixtures (prose, code, chat, multilingual odds and ends).
The slices are taken from the files as of the commit that added this script; later edits to docs/PLAN.md shift them.

  route-corpus.py <out folder>     then   pim-route <model> out.route --ngram <prefix> --max-tokens 350 <out folder>/*.txt"""
import json, sys, os
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
def w(n, t): open(os.path.join(out, n), 'w').write(t)
rd = lambda p: open(p).read()
plan, readme, hand = rd('docs/PLAN.md'), rd('README.md'), rd('docs/HANDOFF.md')
w('train-bench.txt', rd('tests/data/bench-prompt.txt'))
i = plan.index('## Milestone 5'); w('train-plan1.txt', plan[i:i + 1700])
i = plan.index('## Milestone 3') if '## Milestone 3' in plan else 2000; w('train-plan2.txt', plan[i:i + 1700])
w('train-code1.txt', rd('src/qwen4.cpp')[3000:4300])
w('train-code2.txt', rd('src/json_grammar.cpp')[2500:3800])
w('train-code3.txt', rd('tools/gen-reference.py')[1500:2800])
chat = json.load(open('tests/data/lfm3-chat.json'))['cases']
texts = [c['text'].replace('<|startoftext|>', '') for c in chat if len(c['text']) > 150]
w('train-chat1.txt', '\n'.join(texts[:12])[:1500])
w('train-chat2.txt', '\n'.join(texts[40:55])[:1500])
tk = json.load(open('tests/data/qwen4-tokenizer.json'))['cases']
tt = [c['text'] for c in tk if 60 < len(c['text']) < 400]
w('train-multi1.txt', '\n'.join(tt[:40])[:1500])
w('train-multi2.txt', '\n'.join(tt[200:240])[:1500])
i = hand.index('## Where things stand'); w('held-prose.txt', (hand[i:] + readme[:1500])[:1300])
w('held-code.txt', rd('src/kernels.cpp')[600:1700])
w('held-chat.txt', '\n'.join(texts[80:95])[:1300])
