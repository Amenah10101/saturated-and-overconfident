"""
build_gsm8k_heldout.py — builds a SECOND, non-overlapping sample of GSM8K
questions, for the "did we overfit our pipeline to the original 300?" check.

Excludes every question already in benchmark_gsm8k.py, then samples fresh
ones with a different seed. Smaller than the original (34+33+33=100 instead
of 300) since this is a cheap validation check, not a full second dataset --
we're not trying to re-establish the whole study, just confirm the pipeline
(now frozen, no more tuning) wasn't quietly fit to the original 300 questions.
"""
from datasets import load_dataset
import re

N_PER_DIFFICULTY = 34  # ~100 total (34 easy + 33 medium + 33 hard)
SEED = 43  # different from the original build's seed=42, on purpose

def get_step_count(solution_text):
    return len(re.findall(r'<<[^>]+>>', solution_text))

def get_final_answer(solution_text):
    match = re.search(r'####\s*([\-\d,\.]+)', solution_text)
    if not match:
        return None
    return match.group(1).replace(',', '')

# Load the ORIGINAL benchmark to know which questions must be excluded.
from benchmark_gsm8k import BENCHMARK as ORIGINAL_BENCHMARK
ORIGINAL_SUFFIX = " Answer with just the number."
original_question_texts = set()
for item in ORIGINAL_BENCHMARK:
    q = item['question']
    if q.endswith(ORIGINAL_SUFFIX):
        q = q[:-len(ORIGINAL_SUFFIX)]
    original_question_texts.add(q.strip())

print(f"Excluding {len(original_question_texts)} questions already used in the original benchmark...")

print("Loading GSM8K...")
dataset = load_dataset("openai/gsm8k", "main", split="test")
scored = []
for item in dataset:
    q_text = item['question'].strip()
    if q_text in original_question_texts:
        continue  # skip anything already in the locked 300-question set
    answer = get_final_answer(item['answer'])
    if answer is None:
        continue
    steps = get_step_count(item['answer'])
    scored.append({'question': item['question'], 'answer': answer, 'steps': steps})

scored.sort(key=lambda x: x['steps'])

n = len(scored)
easy_pool = scored[:n // 3]
medium_pool = scored[n // 3: 2 * n // 3]
hard_pool = scored[2 * n // 3:]

import random
random.seed(SEED)

easy = random.sample(easy_pool, N_PER_DIFFICULTY)
medium = random.sample(medium_pool, N_PER_DIFFICULTY - 1)
hard = random.sample(hard_pool, N_PER_DIFFICULTY - 1)

with open('benchmark_gsm8k_heldout.py', 'w', encoding='utf-8') as f:
    f.write("BENCHMARK = [\n")
    for difficulty, items in [('easy', easy), ('medium', medium), ('hard', hard)]:
        f.write(f"    # --- {difficulty} ---\n")
        for i, item in enumerate(items):
            q = item['question'].replace('"', '\\"').replace('\n', ' ')
            f.write(f'    {{"id": "heldout_{difficulty}_{i+1}", "difficulty": "{difficulty}",\n')
            f.write(f'     "question": "{q} Answer with just the number.",\n')
            f.write(f'     "answer": "{item["answer"]}"}},\n')
    f.write("]\n")

total = len(easy) + len(medium) + len(hard)
print(f"Wrote benchmark_gsm8k_heldout.py with {total} questions (confirmed non-overlapping with the original 300)")
