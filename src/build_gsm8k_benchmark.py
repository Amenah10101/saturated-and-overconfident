from datasets import load_dataset
import re

N_PER_DIFFICULTY = 100  # 100 easy + 100 medium + 100 hard = 300 questions total
def get_step_count(solution_text):
    # GSM8K solutions mark each calculation like <<2+2=4>> - count them
    # as a proxy for how many reasoning steps the problem needs
    return len(re.findall(r'<<[^>]+>>', solution_text))

def get_final_answer(solution_text):
    # GSM8K answers end with "#### 42" - extract just the number
    match = re.search(r'####\s*([\-\d,\.]+)', solution_text)
    if not match:
        return None
    return match.group(1).replace(',', '')

print("Loading GSM8K...")
dataset = load_dataset("openai/gsm8k", "main", split="test")
scored = []
for item in dataset:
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
random.seed(42)  # reproducible selection

easy = random.sample(easy_pool, N_PER_DIFFICULTY)
medium = random.sample(medium_pool, N_PER_DIFFICULTY)
hard = random.sample(hard_pool, N_PER_DIFFICULTY)

with open('benchmark_gsm8k.py', 'w', encoding='utf-8') as f:
    f.write("BENCHMARK = [\n")
    for difficulty, items in [('easy', easy), ('medium', medium), ('hard', hard)]:
        f.write(f"    # --- {difficulty} ---\n")
        for i, item in enumerate(items):
            q = item['question'].replace('"', '\\"').replace('\n', ' ')
            f.write(f'    {{"id": "{difficulty}_{i+1}", "difficulty": "{difficulty}",\n')
            f.write(f'     "question": "{q} Answer with just the number.",\n')
            f.write(f'     "answer": "{item["answer"]}"}},\n')
    f.write("]\n")

print(f"Wrote benchmark_gsm8k.py with {len(easy)+len(medium)+len(hard)} questions")
print(f"Step-count ranges — easy: {easy_pool[0]['steps']}-{easy_pool[-1]['steps']}, "
      f"medium: {medium_pool[0]['steps']}-{medium_pool[-1]['steps']}, "
      f"hard: {hard_pool[0]['steps']}-{hard_pool[-1]['steps']}")