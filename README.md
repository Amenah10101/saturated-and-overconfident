# Saturated and Overconfident: Answer-Token Probability versus Self-Consistency as Confidence Signals in Small Language Models

Code, logged model outputs and analysis plan for the paper by Amenah Alghanim.

The paper compares two confidence signals for one greedy answer. LP is the mean probability of the answer-span tokens. SC is the share of five sampled answers that agree with the greedy answer. Both are tested on DeepSeek-R1-Distill-Qwen-1.5B, Qwen2.5-1.5B-Instruct and Llama-3.2-1B-Instruct with GSM8K, TriviaQA and ARC-Challenge, all run in bf16 with Hugging Face Transformers.

## What is here

| Folder | Contents |
|---|---|
| `src/` | Scripts that run the models, the question files, and the analysis plan (`PREREGISTRATION_*.md`) |
| `results/<model>/logged/` | One CSV row per generation, plus per-token logs (`.tokens.jsonl.gz`) |
| `results/summary/` | Tables, text reports and figures written by the analysis scripts |
| `analysis/` | Scripts that turn the logged outputs into the numbers in the paper |

## Recompute the numbers

No GPU is needed. Install the first block of `requirements.txt`, then run any script from the repository root:

```bash
python analysis/phase1_analysis_v1.0.py
```

Each script writes its output to `results/summary/`.

| Script (in `analysis/` unless a path is given) | What it computes |
|---|---|
| `phase1_analysis_v1.0.py` | GSM8K: AUROC, calibration, cost |
| `phase2_triviaqa_v1.1.py` | TriviaQA, strict and lenient grading |
| `phase2_arc_v1.0.py` | ARC-Challenge |
| `phase1_extras_v1.1.py` | Length baseline, recalibration, adaptive sampling |
| `adaptive_arc_v1.0.py` | Adaptive sampling on ARC-Challenge |
| `phase1_replication_boxed_v1.0.py` | Replication seeds and the second DeepSeek prompt |
| `rerun4096_v1.0.py` | Generations rerun with a 4096-token limit |
| `zero_confidence_v1.0.py` | All questions kept, including unanswered ones |
| `extraction_split_v1.0.py` | Boxed answers against the last-number fallback |
| `signal_variants_v1.0.py` to `v1.4.py` | Other definitions of the signal, earlier mentions of the answer, added information |
| `probe_analysis_v1.1.py` | Forced-answer probes |
| `triviaqa_text_checks_v1.0.py` | Answer length and word matches on TriviaQA |
| `lp_precision_check_v1.0.py --analyze-only` | bf16 against float32 |
| `grading_check_v1.0.py` | Effect of GSM8K parsing errors on the results |
| `review_additions_v1.0.py` | AURC, fewer samples, Bonferroni intervals, Brier and equal-mass ECE, boxed-answer check |
| `triviaqa_format_split_v1.0.py` | TriviaQA: LP and SC split by how the answer was extracted |
| `src/masking_test_v1.1.py analyze` | Masking test (run as `python src/masking_test_v1.1.py analyze`) |
| `make_gap_figure_v1.0.py` | Figure 1 |
| `make_figures_v1.1.py` | Figures 2 and 3 |

Parts of `signal_variants_v1.0.py` to `v1.3.py` need the three model tokenizers, which Transformers downloads from Hugging Face. Without them those parts are skipped and the script overwrites its output with the shorter report.

## Run the models again

Install all of `requirements.txt`. The scripts resume where they stopped and skip finished runs. Llama 3.2 is a gated model on Hugging Face, so you need to accept its license there first.

From `src/`:

```bash
python run_logged_v1.1.py --selftest
python run_logged_v1.1.py qwen gsm8k-main greedy
python run_logged_v1.1.py qwen gsm8k-main sample --seeds 0 --top_p 0.9 --top_k 40
python run_logged_qa_v1.1.py qwen triviaqa greedy
python run_logged_qa_v1.1.py qwen triviaqa sample --seeds 0 --top_p 0.9 --top_k 40
```

Use `qwen`, `llama` or `deepseek` for the model, and `gsm8k-main` or `gsm8k-heldout` for the GSM8K sets. The Windows batch files cover the rest: `run_everything_v1.0.bat` (ARC-Challenge, the boxed prompt, replication seeds), `run_reruns_v1.0.bat` (4096-token reruns) and `run_probes_v1.1.bat` (forced-answer probes). One boxed-prompt run is not in the batch files: `python run_logged_v1.1.py deepseek gsm8k-main greedy --prompt boxed`. The masking test is `masking_test_v1.1.py qwen` (and `llama`, `deepseek`), and the float32 rescoring is `analysis/lp_precision_check_v1.0.py`.

Greedy decoding on a GPU is not bit-identical near ties, so a new run can differ slightly from the logged one.

## Versions

A number such as `v1.1` in a file name is kept so that the analysis history can be followed. The analysis plan is cumulative and `PREREGISTRATION_v1.12.md` is the latest. The `signal_variants` scripts are successive analyses, not replacements, and later ones load earlier ones. `masking_test_v1.0.py` is the first masking run and `v1.1` adds the nearest-number control.

The early entries of the analysis plan mention an earlier exploratory study with quantized models. Its data and results are not used in the paper and are not included here.

## License

MIT, see `LICENSE`. The datasets and model weights have their own licenses.
