"""Runs the six step 1 tests in order and saves a summary to step1/outputs/summary.txt.
Free: no API calls (mock models and saved logs only)."""
import os
import subprocess
import sys
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
TESTS = ["test1_april_labels", "test2_smoke_reproduction", "test3_judge_prompts",
         "test4_call_counts", "test5_judge_sees_original", "test6_simulation"]
env = dict(os.environ, HF_HUB_DISABLE_SYMLINKS_WARNING="1", PYTHONIOENCODING="utf-8")
summary = []
for t in TESTS:
    p = subprocess.run([sys.executable, f"{t}.py"], cwd=HERE, env=env, capture_output=True, text=True, encoding="utf-8")
    passed = p.returncode == 0 and "RESULT: PASS" in p.stdout
    summary.append(f"{t}: {'PASS' if passed else 'FAIL'}")
    print(summary[-1], flush=True)
    if not passed:
        print(p.stdout[-2000:], p.stderr[-3000:])
summary.append(f"ALL SIX PASS: {all(s.endswith('PASS') for s in summary)}")
print(summary[-1])
(HERE / "outputs" / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
