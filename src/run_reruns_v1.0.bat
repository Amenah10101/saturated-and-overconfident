@echo off
rem run_reruns_v1.0.bat -- reruns the greedy generations that hit the 2048-token cap, this time with a 4096-token limit.
rem Put this file in the repo's src folder and double-click it (or run it from cmd inside src).
rem Safe to stop at any time (close the window) and safe to run again: it resumes where it stopped and skips what is finished.
rem It writes NEW files (<benchmark>_greedy_rerun4096.csv) and never touches the original results.
rem Combinations with no truncated question print "nothing to rerun" and are skipped.
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8

echo.
echo ===== Small models first (a few questions each) =====
py rerun_truncated_v1.0.py qwen gsm8k-main
py rerun_truncated_v1.0.py qwen gsm8k-heldout
py rerun_truncated_v1.0.py qwen triviaqa
py rerun_truncated_v1.0.py qwen arc
py rerun_truncated_v1.0.py llama gsm8k-main
py rerun_truncated_v1.0.py llama gsm8k-heldout
py rerun_truncated_v1.0.py llama triviaqa
py rerun_truncated_v1.0.py llama arc

echo.
echo ===== DeepSeek (most of the questions; the long ones) =====
py rerun_truncated_v1.0.py deepseek gsm8k-main
py rerun_truncated_v1.0.py deepseek gsm8k-heldout
py rerun_truncated_v1.0.py deepseek triviaqa
py rerun_truncated_v1.0.py deepseek arc

echo.
echo ===== Status of every rerun =====
py rerun_truncated_v1.0.py --status
pause
