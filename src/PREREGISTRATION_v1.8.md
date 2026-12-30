# Pre-registration: calibration signals of small language models (v1.8)

Written on 2026-11-22 (v1.1 replaces v1.0 the same day, before any run: sampling is now drawn in batches and the sampling settings follow the baseline), before any new data for the stronger study were collected. Commit this file to the repository before running anything from Phase 1 onwards, and tag the commit `prereg-v1.2` (for this version, `prereg-v1.4`) (v1.2 differs from v1.1 only in this title and in the Deviations section; v1.3 differs from v1.2 only in this title and in the Deviations section, where the entries dated 2026-12-02 were added; v1.4 differs from v1.3 only in this title and in the Deviations section, where the entries dated 2026-12-04 were added). After data collection starts, this file is not edited; changes go into the "Deviations" section at the end, with the date and the reason.

The baseline is the existing study (paper v3.3, repository v1.5): 400 GSM8K questions, three models, Ollama runs. Everything below concerns the new runs.

## 1. Question

Are answer-token probability (log-prob, LP) and agreement among sampled answers (self-consistency, SC) reliable confidence signals for small post-trained language models, and does the answer depend on post-training, model size, or the benchmark?

## 2. Models, benchmarks, prompts

Phase 1 (existing questions, bf16 through Hugging Face Transformers):
- Qwen/Qwen2.5-1.5B-Instruct, meta-llama/Llama-3.2-1B-Instruct, deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B.
- GSM8K main set (300) and held-out set (100), the same questions as the baseline.
- Prompts: the baseline prompts ("original"). In addition, DeepSeek is run with the same step-by-step and `\boxed{}` prompt as the other two models ("boxed").

Phase 2 (added later; this section is extended by a dated note before those runs start): the full GSM8K test split, MATH-500, a short-answer factual QA set, and base and larger versions of the same families.

## 3. Decoding (explicit; nothing is inherited from the model's generation_config.json)

| Setting | Greedy runs | Sampling runs |
|---|---|---|
| temperature | none (argmax) | 0.7 (DeepSeek "boxed" condition also 0.6) |
| top_p | none | 0.9 (primary, as in the baseline's Ollama runs); 1.0 in one sensitivity condition |
| top_k | off | 40 (primary); off in the same sensitivity condition |
| repetition penalty | 1.0 | 1.0 |
| max new tokens | 2048 (4096 as a separate condition for DeepSeek) | 2048 |
| samples | not applicable | one batched call per question returns 5 samples; the call seed is 0 for the main set, 10 and 20 for two independent replication sets |

The baseline's sampling used Ollama's documented defaults (top_k 40, top_p 0.9, repeat penalty 1.0, i.e. disabled; see https://docs.ollama.com/modelfile.md) unless a model's own Modelfile overrides them; open item 1 in section 9 confirms this. The sensitivity condition (top_p 1.0, top_k off) is run for Qwen on the main set only.

Reason for the explicit settings: the baseline's Ollama runs and the earlier bf16 script used whatever defaults those tools apply (for Qwen2.5-Instruct the Hugging Face generation_config.json sets repetition_penalty 1.1, top_k 20 and top_p 0.8). The new runs report their settings in full.

## 4. Signals (all computed from the raw logits, before temperature or top-p)

- LP-mean: mean token probability over the answer span (the baseline signal). Span rules are those of `src/confidence.py`.
- LP-min, LP-first-token, LP-digits (tokens that contain a digit only).
- Sequence mean log-probability and mean entropy over the whole generated trace; entropy at the first answer token.
- SC: majority answer among the valid samples of one set of five, confidence = share of valid samples that agree with it. Two answers agree if they have the same numeric value ("42" and "42.00" agree). Samples with no parseable number are not counted in the denominator.
- Probability-weighted vote, mean probability of the majority answer, agreement times mean probability.

## 5. Hypotheses

Each is tested as written. A hypothesis that fails is reported as failed.

| ID | Hypothesis | Test | Counts as supported if |
|---|---|---|---|
| H1 | SC ranks answers better than LP | paired AUROC difference (SC minus LP) per model and benchmark, question-level bootstrap | the 95% interval excludes zero in most model-by-benchmark cells, with the same sign everywhere |
| H2 | The instruct version of a model is more saturated than its base version, on the same prompt | difference in mean confidence and in LP AUROC, base minus instruct, per size and family | an interval excluding zero in the predicted direction in most pairs (Phase 2) |
| H3 | LP read before the model has finished reasoning ranks better than LP after it commits | forced-answer probes at 0, 25, 50, 75, 100% of the trace | AUROC at 100% is lower than at an earlier cut, with the interval of the difference excluding zero |
| H4 | No full-trace signal (sequence mean log-prob, mean entropy) beats SC | paired AUROC difference with SC | no such signal has a positive difference with an interval excluding zero |
| H5 | An adaptive sampling rule matches five fixed samples at lower expected cost | AURC at matched expected tokens, rule defined in section 7 | adaptive AURC is not worse by more than 0.01 at equal or lower expected tokens |

## 6. Metrics and statistics

- AUROC (correct answers versus incorrect ones, ties count 0.5), ECE with 10 equal-width bins (also reported with 10 equal-mass bins), Brier score, AURC, share wrong among confidence above 0.99.
- Intervals: question-level paired bootstrap, 5000 resamples, 95% percentile interval. Multiple models and benchmarks are reported together; no result is dropped.
- Accuracy over all questions counts a missing answer as wrong. Calibration is computed on answered questions, with the number answered always reported.
- All numbers in the paper are produced by scripts in `analysis/`; `python analysis/run_all_checks_v1.0.py` must report zero unexplained mismatches against the paper before submission.

## 7. Adaptive sampling rule (H5), fixed in advance

Draw samples one at a time. Stop as soon as two samples agree and no other answer has appeared (2 of 2), or after 3 samples when 2 of 3 agree; otherwise continue to a maximum of 5. Confidence = share of drawn valid samples that agree with the majority. Expected cost = mean total tokens of the samples actually drawn. Compared against fixed k = 1 to 5 at matched expected tokens. The rule is not tuned on the results.

## 8. Exclusions and data handling

- A generation with no parseable answer is counted wrong for accuracy and excluded from calibration; the count is reported.
- No question is dropped after seeing results. Runs that crash are rerun with the same settings.
- Raw outputs, per-token files and summaries are kept in `results/<model>/logged/`.

## 9. Open items to settle before the first run

1. Run `ollama show qwen2.5:1.5b-instruct --parameters` (and the same for `llama3.2:1b` and `deepseek-r1:1.5b`) and record the output. Any line there overrides Ollama's defaults for that model; if a model sets its own temperature, top_k, top_p or repeat penalty, the settings in section 3 are updated before the first sampling run. The baseline's sampling settings are not recorded in the paper and must be stated there.
2. Decide whether the 4096-token DeepSeek condition is run on the whole set or only on questions that hit the 2048 cap.

## Deviations (append only)

2026-11-26 (all entries below were written after Phase 1 and the TriviaQA runs; none of them changes sections 1 to 9 above):

1. Commit status. The author must record here whether PREREGISTRATION_v1.1.md was committed, and on what date, relative to the first Phase 1 run (2026-11-22 to 2026-11-23). If it was not committed before the runs, the paper states that the hypotheses were written before the analysis but after data collection.
2. Seeds. Section 3 says "the call seed is 0 for the main set, 10 and 20 for two independent replication sets". Only seed 0 has been run so far. Replication runs use `--seeds 10 --tag rep10` and `--seeds 20 --tag rep20`.
3. TriviaQA (listed in section 2 as "a short-answer factual QA set"). Details that were not specified before the runs: 500 questions from `mandarjoshi/trivia_qa` rc.nocontext validation, shuffled with random.Random(0); one prompt for all three models (answer as a short phrase inside \boxed{}); answer extraction: last \boxed{} content, else the last line (after </think> for DeepSeek), with leading boxed or "Answer:" text removed, answers over 100 characters count as no answer; strict grading = normalised exact match against any alias; agreement between samples = equality of normalised answers. Lenient grading (an alias occurs inside the answer) was added after seeing that Llama answers in sentences; it is reported only as a labelled sensitivity analysis.
4. Analyses beyond H1 to H5, run after the data: trace-length baseline and a logistic combination with answer-token probability, Platt versus isotonic recalibration, signal variants. These are exploratory. H5 was evaluated with the rule in section 7: it failed in the cells where the point estimate was worse than the fixed-k curve by more than 0.01.
5. Third benchmark and hypothesis H6 (decided after seeing the GSM8K and TriviaQA results). Benchmark: ARC-Challenge, 500 questions from the test split chosen with random.Random(0). The model may reason first and must give the final choice as \boxed{letter}; answer correctness = letter match; agreement = same letter; answer-token probability = probability of the letter token. H6: on ARC-Challenge, agreement with the greedy answer (same-prediction scoring) has a higher AUROC than answer-token probability (LP mean) in at least two of the three models, with the 95% paired-bootstrap interval of the difference excluding zero. If H6 fails, it is reported as failed. The wider idea that agreement helps on reasoning tasks and not on recall tasks is a post hoc explanation of the GSM8K and TriviaQA results and is only confirmed or contradicted by H6 on this one benchmark.

2026-12-02 (written after all Phase 1 and Phase 2 runs had finished; none of these entries changes sections 1 to 9 or the entries above):

6. Commit record (resolves item 1 above). The repository was put under git on 2026-11-26, after the Phase 1 and TriviaQA runs and while the ARC runs were in progress. The first commit is 1c03b1a ("Metacognitive budget repo, phase 2 state"). No earlier commit exists, so the dates written in this file are the author's own record and cannot be verified from the repository history. The paper states this.
7. Seeds (resolves item 2 above). The replication runs with sampling seeds 10 and 20 on the GSM8K main set finished for all three models. They are reported as a robustness check of H1 per seed. Seed 0 stays the reported run in every primary table.
8. DeepSeek "boxed" prompt (section 2). It was run on the main and held-out sets, greedy and five samples, with seed 0. The original prompt stays the primary condition for DeepSeek; the boxed prompt is reported as a labelled sensitivity analysis, with H1 evaluated under both prompts.
9. Truncated greedy answers (resolves open item 2 of section 9 and the 4096-token row of section 3). The 4096-token condition is run only on the questions whose greedy generation hit the 2048-token cap, for all three models and the four primary question sets (GSM8K main, GSM8K held-out, TriviaQA, ARC-Challenge), with the prompt and extraction unchanged. At the time of writing 165 greedy generations hit the cap (161 DeepSeek, 2 Qwen, 2 Llama). Sampled generations are not rerun, because individual samples cannot be reproduced. The 2048-token results stay the primary numbers. The 4096-token results are reported as a labelled sensitivity analysis (how many of these questions finish, how many are then correct, and whether any conclusion changes). Which run is reported is not decided by the outcome.
10. ARC-Challenge answer rule (extends entry 5). A reply with no readable letter counts as no answer (strict rule, primary). The share of such replies is reported for each model as a result in its own right. Crediting the option text a model writes instead of a letter was considered and is not used.
11. Data handling. One byte in results/llama3.2-1b/logged/gsm8k-main_sample_rep20.csv (a degree sign in the model answer "-3C" for question easy_8, written as a single Windows-1252 byte) was converted to its UTF-8 form before analysis. No value in the file changed.

2026-12-04 (written before any of the variants below was computed on the new runs; the signals of section 4 other than these, and H4, had been analysed before. These entries add hypotheses and change nothing above):

12. Signal-variants analysis (new hypothesis H7). Question: is the weakness of answer-span probability an artifact of how that signal is defined? Variants, all computed for the greedy answer from the saved token logs:
    (a) LP mean, the signal of sections 4 and 5 (the baseline);
    (b) geometric mean of the token probabilities over the answer span;
    (c) joint probability of the answer span (product of its token probabilities);
    (d) previous-mention LP: the mean token probability of the closest earlier occurrence, in the generated text, of the same sequence of token ids as the answer span. It is defined only where such an occurrence exists; the share of answers that have one is reported.
    Evaluation: same-prediction questions as in H1; GSM8K main and held-out pooled (primary) and each set separately; TriviaQA strict as a secondary set, where answers span several tokens and (a), (b) and (c) differ. Metric: AUROC; paired question-level bootstrap, 5000 resamples, seed 20261204. A variant closes the gap in a cell if (variant minus LP) has a 95% interval above zero and (SC minus variant) has an interval that includes zero or lies below zero. H7 is supported if at least one variant closes the gap in at least two of the three models on GSM8K pooled. Otherwise the paper states that the weakness of LP is not an artifact of the span definition. Every variant is reported either way.
    Copying description (no decision rule): the share of answered questions whose answer has a previous mention; mean confidence, share above 0.99 and accuracy for questions with and without one; AUROC of LP and of previous-mention LP on the questions that have one.
13. Ensembling control (new hypothesis H8). Question: is the advantage of SC explained by averaging answer-span probabilities over the same five samples? Variants, for the greedy answer, from the same five samples as SC: (a) aggregate LP: mean answer-span probability over the valid samples, whatever each sample answered; (b) agreeing-sample LP: mean answer-span probability of the samples that agree with the greedy answer (0 when none agrees); (c) agreement times (b), which equals the sum of the answer-span probabilities of the agreeing samples divided by the number of valid samples. H8 is supported if, in most model-by-benchmark cells (GSM8K pooled, TriviaQA strict, ARC, for each of three models), the AUROC of SC minus that of the best of (a) to (c) in the cell has a 95% interval above zero. The best variant is the one with the highest AUROC in that cell, a choice that makes the test harder for SC.
14. Implementation. The analysis is analysis/signal_variants_v1.0.py. It re-derives each answer span from the saved token logs with the same extraction functions as the runners and checks the result against the span statistics stored in the result files; rows that fail the check are counted, reported and excluded from the variants that need token logs. It needs the local tokenizers of the three models.

2026-12-04 (written after the signal-variants run and after the ARC adaptive run described in entry 17; entry 17 was decided before that run, entries 15 and 16 record what had already happened):

15. Correction to entry 14. The first version of the script (signal_variants_v1.0.py) decoded every token log with skip_special_tokens=False. The TriviaQA runner decodes with skip_special_tokens=True, so for TriviaQA every row failed the text check and was excluded; GSM8K was unaffected. The fixed script is signal_variants_v1.1.py, which uses the decoding of the runner that wrote each file. Its GSM8K numbers are identical to those of v1.0; TriviaQA now reproduces 1380 of 1380 answered questions. Results reported in the paper come from v1.1. Part A (H8) does not use token logs and is identical in both versions.
16. Exploratory length check (not preregistered, labelled as such in the paper). After the TriviaQA variants showed a large gain for the joint probability of the answer span in Llama, answer length was checked from the stored span_tokens column: AUROC of "shorter span is more likely correct", mean span length of correct and wrong answers, and the AUROC of LP within span-length groups (1, 2, 3 or more tokens). It was run to explain the result and is not used to accept or reject H7, whose decision rule (entry 12, GSM8K pooled) is unchanged.
17. H5 on ARC-Challenge. H5 was evaluated on GSM8K and TriviaQA only (phase1_extras_v1.1.py). The same rule (section 7), the same fixed-k comparison and the same decision rule are applied to ARC with analysis/adaptive_arc_v1.0.py, which reuses the functions of phase1_extras_v1.1.py unchanged; bootstrap 2000 resamples, seed 20261204. Correctness of a majority answer is the equality of the letter with the answer key.

2026-12-04 (written before any forced-answer probe was run; entries 18 and 19 specify the H3 test of section 5):

18. H3 protocol (forced-answer probes). Sets: GSM8K main and held-out, greedy generations of seed 0, all three models, the original prompt. Reasoning length T is the number of tokens before the first '</think>' (DeepSeek) or the first '\boxed{' (Qwen, Llama) in the saved greedy text; the token that contains the first character of that marker is not counted. Greedy generations with no such marker (truncated, or no \boxed) are not probed; their number is reported. Cuts: round(f * T) tokens for f = 0, 0.25, 0.5, 0.75, 1.0 (Python rounding). After each cut, the saved reasoning tokens are followed by a fixed suffix ("</think>" and a blank line, then "The final answer is \boxed{" for DeepSeek; a blank line and the same sentence for Qwen and Llama) and the model continues greedily for at most 24 tokens. The forced answer is the text before the first closing brace; no brace means no answer. Its correctness uses the runner's rule (numeric equality with the gold answer) and its LP is the mean probability of the tokens that overlap the answer text, as in the runner. Test: the AUROC of LP for the correctness of the forced answer at each cut, on the questions with a parseable forced answer at all five cuts, with the question-level paired bootstrap (5000 resamples, seed 20261204) of the difference between the AUROC at 100% and at each earlier cut. H3 is supported if, in at least two of the three models, the AUROC at 100% is lower than at some earlier cut and the 95% interval of the difference lies below zero. Four comparisons per model are made; they are all reported and the rule above is the only decision rule. Descriptive, no decision rule: accuracy at each cut, mean LP, share of LP above 0.99, and the share of forced answers equal to the final greedy answer. The forced suffix is not tuned; a different suffix would be a new analysis reported as such.
19. Implementation. Probes: src/probe_forced_answer_v1.0.py (GPU, resumable, writes results/<model>/logged/<benchmark>_probe.csv). Analysis: analysis/probe_analysis_v1.0.py (CPU). The greedy token files are used as the reasoning; the probe does not regenerate the reasoning, so GPU non-determinism of greedy decoding does not affect it.

2026-12-04 (written after the first probe run of Llama on GSM8K main had shown how many replies were skipped, and before any probe result was analysed):

20. Reasoning end for Qwen and Llama (amends entry 18). The first Llama run skipped 258 of 300 greedy replies because they contain no \boxed{ (the model answered in plain text; the runner's own rule then takes the last number). For Qwen and Llama the reasoning now ends at the first \boxed{ if there is one; otherwise at the start of the line that holds the answer found by the runner's extraction rule (the start of the answer itself if it is on the first line); a truncated reply without \boxed has no end. DeepSeek is unchanged (</think>). Probe rows already written under the earlier rule (replies with \boxed{) are kept, since the new rule gives the same cut for them. The script is probe_forced_answer_v1.1.py. The number of replies not probed is still reported for every model and set.

2026-12-05 (written before the two analyses below were run. Known at the time of writing: the sizes of the GSM8K subsets without an earlier mention of the answer, 39, 28 and 84 answered questions for DeepSeek, Qwen and Llama, and the share of those answers with LP above 0.99, from signal_variants_v1.1. The AUROC of LP, and of SC, on these subsets had not been computed):

21. Copying test (extends entry 12). Question: when the answer in the greedy reasoning is not a repeat of an earlier mention, does LP rank correct and wrong answers as well as SC? Data: GSM8K main and held-out pooled, each model separately; the same-prediction questions of H1 that have no earlier mention of the answer (has_prev = false in signal_variants, same span re-derivation). Statistic: AUROC of SC minus AUROC of LP on that subset, paired question-level bootstrap, 5000 resamples, seed 20261205, over the subset. Per-model outcome: "gap persists" if the 95% interval lies above zero; otherwise "gap closes" if the upper end of the interval is below +0.10; otherwise "inconclusive". A subset with no correct or no wrong answer is "not evaluable". Overall: the copying account of the weakness of LP is supported if the gap closes in at least two of three models, contradicted if it persists in at least two of three, and inconclusive otherwise. An inconclusive result is reported as inconclusive. Descriptive, no decision rule: subset sizes, accuracy, mean LP, share of LP above 0.99, AUROC of LP and SC on the subset with an earlier mention, and the AUROC of LP on the two subsets. The subsets are small and are selected by the answer's position in the text, which is related to question difficulty, so this is a test of the copying account and not a causal test. The copying analysis is run for GSM8K only; no copying claim is made for ARC-Challenge, whose token logs are not analysed for this.
22. Zero-confidence sensitivity (new, exploratory). Question: do the SC versus LP results depend on dropping the questions without a usable answer? Data: all questions of each set (GSM8K main and held-out pooled, TriviaQA strict, ARC-Challenge), each model. A question gets confidence 0 for both signals when either signal is missing: no parseable greedy answer, or a greedy answer but no valid sample (SC undefined). Correctness is unchanged (no answer counts as wrong; a correct greedy answer with no valid sample stays correct). Both signals are therefore scored on the same questions, with the same correctness. Reported: n, number given zero for each reason, AUROC of LP and of SC, SC minus LP with a paired bootstrap interval (5000 resamples, seed 20261205), and ECE of each. No decision rule; the paper states whether the sign or the significance of SC minus LP changes in any cell relative to Table 1.
23. Implementation. analysis/signal_variants_v1.2.py (entry 21; it reuses the functions of signal_variants_v1.1.py unchanged and adds only this part) and analysis/zero_confidence_v1.0.py (entry 22). Both have a --selftest option.
