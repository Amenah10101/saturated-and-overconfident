"""triviaqa_text_checks_v1.0.py -- the two TriviaQA text checks reported in the appendix.

  1. Whole-word match: in how many greedy answers does the answer already appear in the text before the answer span
     (case-insensitive, punctuation ignored, independent of tokenization)?
  2. Length check (exploratory): AUROC of a score that ranks shorter answers higher, and the mean answer-span length in
     tokens for correct and wrong answers.

Uses all answered questions. Run from anywhere:   python analysis/triviaqa_text_checks_v1.0.py
Reads results/<model>/logged/triviaqa_greedy.csv and .tokens.jsonl.gz. Writes results/summary/triviaqa_text_checks_v1.0.txt
"""
import gzip, importlib.util, json, os, re, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import paperlib as pl

_spec = importlib.util.spec_from_file_location('qa', os.path.join(os.path.dirname(HERE), 'src', 'run_logged_qa_v1.1.py'))
qa = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(qa)      # answer-span rules of the runner


def words(s):
    return ' ' + ' '.join(re.sub(r'[^0-9a-z]+', ' ', str(s).lower()).split()) + ' '


say = pl.Out('triviaqa_text_checks_v1.0')
say(f'{"model":9} {"n":>4} {"earlier word match":>18} {"AUROC shorter":>13} {"len correct":>11} {"len wrong":>9}')
for name, tag in pl.TAGS.items():
    base = os.path.join(pl.RES, tag, 'logged', 'triviaqa_greedy')
    d = pd.read_csv(base + '.csv')
    with gzip.open(base + '.tokens.jsonl.gz', 'rt', encoding='utf-8') as f:
        text = {r['id']: r['text'] for r in map(json.loads, f)}
    d = d[d['got_final_answer'].astype(str) == 'True']
    hits = 0
    for r in d.itertuples():
        t = text[r.id]
        span, _ = qa.find_span(t, str(r.truncated) == 'True', 'deepseek' if name == 'DeepSeek' else 'other')
        if span is not None:
            answer = words(t[span[0]:span[1]])
            hits += answer.strip() != '' and answer in words(t[:span[0]])
    correct = d['is_correct'].astype(str) == 'True'
    say(f'{name:9} {len(d):4d} {hits:18d} {pl.auroc(-d["span_tokens"], correct):13.3f} '
        f'{d.loc[correct, "span_tokens"].mean():11.2f} {d.loc[~correct, "span_tokens"].mean():9.2f}')
say.save()
