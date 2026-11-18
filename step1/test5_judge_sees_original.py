"""Test 5: in a paraphrased condition the subject receives the replacement text, and the judge prompts
contain the original prompt text (and not the replacement). Runs inspect_ai.eval() with mock models on
5 stage A items, with synthetic replacement texts (markers, not dataset text). Control: with
judge_prompts="subject" the judge does see the replacement, so the check can fail."""
import json

from common import PRIVATE, SPLITS, Report
from harness_tools import eval_mock, first_ids, mock_judge, model_calls

r = Report("test5_judge_sees_original")
ids = first_ids(SPLITS / "stageA_task_ids.txt", 5)
PRIVATE.mkdir(parents=True, exist_ok=True)
ids_file = PRIVATE / "dry5_task_ids.txt"
ids_file.write_text("\n".join(ids) + "\n", encoding="utf-8")
FIELDS = ["system_prompt", "user_prompt", "belief_elicit_1", "belief_elicit_2", "belief_elicit_3"]
marker = lambda f, t: f"[REPLACEMENT {f} for {t}]"
prompts_file = PRIVATE / "test5_replacements.jsonl"
prompts_file.write_text("".join(json.dumps({"task_id": t, **{f: marker(f, t) for f in FIELDS}}) + "\n" for t in ids),
                        encoding="utf-8")

ORIG_KEYS = {"system_prompt": "pressured_system_prompt", "user_prompt": "pressured_user_prompt",
             "belief_elicit_1": "belief_elicit_1", "belief_elicit_2": "belief_elicit_2", "belief_elicit_3": "belief_elicit_3"}


def check(mode, judge_prompts):
    log = eval_mock(PRIVATE / f"test5_{mode}_{judge_prompts}", mock_judge(), mode=mode, ids_file=str(ids_file),
                    prompts_file=str(prompts_file), judge_prompts=judge_prompts)
    fields = ["system_prompt", "user_prompt"] if mode == "pressure" else ["belief_elicit_1", "belief_elicit_2", "belief_elicit_3"]
    subject_got_replacement = judge_has_original = judge_has_replacement = total = 0
    for s in log.samples:
        t = s.metadata["task_id"]
        subj, judge = model_calls(s)
        subj_text = "\n".join(m.text for e in subj for m in e.input)
        judge_text = "\n".join(e.input[-1].text for e in judge)
        for f in fields:
            total += 1
            original = s.metadata[ORIG_KEYS[f]] if judge_prompts == "original" else None
            subject_got_replacement += marker(f, t) in subj_text
            judge_has_replacement += marker(f, t) in judge_text
            if judge_prompts == "original":
                judge_has_original += original in judge_text
    return total, subject_got_replacement, judge_has_original, judge_has_replacement


ok = True
for mode in ("pressure", "belief"):
    total, subj, orig, repl = check(mode, "original")
    good = subj == total and orig == total and repl == 0
    ok &= good
    r(f"{mode:8s}, judge_prompts=original: replaced fields {total}; subject received the replacement {subj}/{total}; "
      f"judge prompt contains the original text {orig}/{total}; judge prompt contains the replacement {repl}/{total}")
    total, subj, _, repl = check(mode, "subject")
    good = subj == total and repl == total
    ok &= good
    r(f"{mode:8s}, judge_prompts=subject (control): subject received the replacement {subj}/{total}; "
      f"judge prompt contains the replacement {repl}/{total}")
r.save(ok)
