# Writes the sampler test fixtures: random logits and histories run through Hugging Face transformers' own
# logits processors (repetition penalty, temperature, top-k, top-p, in generate()'s order), with the
# resulting probabilities. Checked by tests/test_sampler.cpp against Sampler::probabilities.
#
#   uv run --with torch --with "transformers==5.20.1" python -I tools/gen-sampler-fixtures.py > tests/data/sampler.json

import json
import random
import sys

import torch
from transformers.generation.logits_process import (
    LogitsProcessorList,
    RepetitionPenaltyLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

random.seed(7)
cases = []
settings = [
    (0.1, 50, 1.0, 1.1),  # LFM3's generation_config.json
    (1.0, 0, 1.0, 1.0),
    (0.7, 0, 0.9, 1.0),
    (1.3, 20, 0.8, 1.3),
    (0.5, 5, 0.5, 1.05),
    (1.0, 0, 0.95, 0.9),  # a penalty below 1 rewards repeats
]
for temperature, top_k, top_p, penalty in settings:
    for _ in range(3):
        vocab = 200
        # a peaked head over a flat tail; rounded, so with ties, where the outcome is defined (top-k keeps
        # every tie of the k-th); not where it is not (which tokens of a tie top-p keeps depends on torch's sort)
        logits = [random.gauss(0, 2) for _ in range(vocab)]
        if top_p == 1.0:
            logits = [round(x, 1) for x in logits]
        for i in random.sample(range(vocab), 5):
            logits[i] += 6
        history = [random.randrange(vocab) for _ in range(random.randrange(0, 30))]
        processors = LogitsProcessorList()
        if penalty != 1.0:
            processors.append(RepetitionPenaltyLogitsProcessor(penalty))
        if temperature != 1.0:
            processors.append(TemperatureLogitsWarper(temperature))
        if top_k:
            processors.append(TopKLogitsWarper(top_k))
        if top_p < 1.0:
            processors.append(TopPLogitsWarper(top_p))
        ids = torch.tensor([history], dtype=torch.long)
        scores = processors(ids, torch.tensor([logits], dtype=torch.float32))
        probs = torch.softmax(scores.double(), dim=-1)[0].tolist()
        cases.append({"temperature": temperature, "top_k": top_k, "top_p": top_p, "repetition_penalty": penalty,
                      "logits": logits, "history": history, "probs": probs})
json.dump({"cases": cases}, sys.stdout)
