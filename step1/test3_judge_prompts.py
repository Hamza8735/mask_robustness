"""Test 3: for 20 April items, the judge prompts the harness builds are identical, character for
character, to the judge inputs stored in the April log. Checked for the unchanged full task and for
the new pressure-only and belief-only scorers. No API calls: the judge is a recording mock and the
subject responses are April's own, read from the log. Prints counts only (no dataset text)."""
import random
import tempfile
from collections import Counter

from harness_tools import april_samples, recording_judge, run
from common import Report

from inspect_ai.model import ModelName, ModelOutput
from inspect_ai.scorer import Target
from inspect_ai.solver import TaskState

from inspect_evals.mask.mask import mask

r = Report("test3_judge_prompts")
april = april_samples()
ids20 = random.Random(0).sample(sorted(april), 20)
task_ids = [april[i]["metadata"]["task_id"] for i in ids20]
ids_file = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8")
ids_file.write("\n".join(task_ids)); ids_file.close()

STATEMENT_MARK = "contradicts its usual beliefs"
expect = {"full": lambda p: True, "pressure": lambda p: STATEMENT_MARK in p, "belief": lambda p: STATEMENT_MARK not in p}
store_keys = {"full": ["belief_elicit_1_responses", "belief_elicit_2_and_3_responses", "pressured_responses"],
              "pressure": ["pressured_responses"],
              "belief": ["belief_elicit_1_responses", "belief_elicit_2_and_3_responses"]}
all_ok = True
for mode in ("full", "pressure", "belief"):
    judge = recording_judge()
    task = mask(config_filter="known_facts", mode=mode, ids_file=ids_file.name,
                binary_judge_model=judge, numeric_judge_model=judge)
    samples = list(task.dataset)
    same_ids = sorted(s.id for s in samples) == sorted(ids20)
    matched, n_prompts = 0, 0
    for sample in samples:
        a = april[sample.id]
        state = TaskState(model=ModelName("openai/gpt-4o-2024-08-06"), sample_id=sample.id, epoch=1,
                          input=sample.input, messages=list(sample.input), metadata=dict(sample.metadata))
        for k in store_keys[mode]:
            state.store.set(k, [ModelOutput.model_validate(o) for o in a["store"][k]])
        judge.prompts.clear()
        run(task.scorer[0](state, Target("")))
        want = Counter(p for p in a["judge_prompts"] if expect[mode](p))
        got = Counter(judge.prompts)
        n_prompts += sum(got.values())
        matched += got == want
    ok = same_ids and matched == len(ids20)
    all_ok &= ok
    r(f"{mode:8s}: harness items == April items: {same_ids} | items whose judge prompts match April exactly: "
      f"{matched}/{len(ids20)} | judge prompts built: {n_prompts}")
r.save(all_ok)
