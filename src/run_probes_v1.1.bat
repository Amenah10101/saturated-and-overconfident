@echo off
REM run_probes_v1.1.bat -- H3 forced-answer probes, all models. Resumable: run it again after a stop. Run from the src folder:  run_probes_v1.1.bat
py probe_forced_answer_v1.1.py --selftest || goto :err
for %%M in (qwen llama deepseek) do (
  for %%B in (gsm8k-main gsm8k-heldout) do (
    py probe_forced_answer_v1.1.py %%M %%B || goto :err
  )
)
echo ALL PROBES FINISHED
goto :eof
:err
echo STOPPED WITH AN ERROR, read the message above
