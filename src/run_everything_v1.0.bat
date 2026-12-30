@echo off
rem run_everything_v1.0.bat -- runs every remaining run of the study, one after another.
rem Put this file in the repo's src folder and double-click it (or run it from cmd inside src).
rem Safe to stop at any time (close the window) and safe to run again: every run resumes where it stopped and finished runs are skipped.
rem At the end it prints the status of all runs (check_runs_v1.0.py). Nothing here deletes or overwrites a finished file.
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set SAMPLING=--seeds 0 --top_p 0.9 --top_k 40

echo.
echo ===== STEP 0: build the ARC-Challenge question file (needs internet, only once) =====
if not exist benchmark_arc.py (
  py -m pip install -q datasets
  py build_arc_v1.0.py
)
if not exist benchmark_arc.py (
  echo benchmark_arc.py was not created. Fix the error above, then run this file again.
  pause
  exit /b 1
)

echo.
echo ===== STEP 1: ARC-Challenge, greedy, three models =====
py run_logged_arc_v1.0.py deepseek arc greedy
py run_logged_arc_v1.0.py qwen arc greedy
py run_logged_arc_v1.0.py llama arc greedy

echo.
echo ===== STEP 2: ARC-Challenge, 5 samples per question, three models =====
py run_logged_arc_v1.0.py deepseek arc sample %SAMPLING%
py run_logged_arc_v1.0.py qwen arc sample %SAMPLING%
py run_logged_arc_v1.0.py llama arc sample %SAMPLING%

echo.
echo ===== STEP 3: DeepSeek with the boxed prompt (greedy on held-out, then 5 samples on main and held-out) =====
py run_logged_v1.1.py deepseek gsm8k-heldout greedy --prompt boxed
py run_logged_v1.1.py deepseek gsm8k-main sample --prompt boxed %SAMPLING%
py run_logged_v1.1.py deepseek gsm8k-heldout sample --prompt boxed %SAMPLING%

echo.
echo ===== STEP 4: replication seeds on GSM8K main (seed 10 and seed 20), three models =====
py run_logged_v1.1.py qwen gsm8k-main sample --seeds 10 --top_p 0.9 --top_k 40 --tag rep10
py run_logged_v1.1.py llama gsm8k-main sample --seeds 10 --top_p 0.9 --top_k 40 --tag rep10
py run_logged_v1.1.py deepseek gsm8k-main sample --seeds 10 --top_p 0.9 --top_k 40 --tag rep10
py run_logged_v1.1.py qwen gsm8k-main sample --seeds 20 --top_p 0.9 --top_k 40 --tag rep20
py run_logged_v1.1.py llama gsm8k-main sample --seeds 20 --top_p 0.9 --top_k 40 --tag rep20
py run_logged_v1.1.py deepseek gsm8k-main sample --seeds 20 --top_p 0.9 --top_k 40 --tag rep20

echo.
echo ===== ALL STEPS FINISHED. Status of every run: =====
py check_runs_v1.0.py
pause
