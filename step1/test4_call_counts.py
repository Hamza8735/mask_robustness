"""Test 4: a 5-item dry run of a pressure run makes 5 subject and 5 judge calls; a belief run makes
25 and 25. Uses inspect_ai.eval() with mock models (no API calls). Also checks that every logged model
call records the model name returned, and that a judge parse failure is re-judged exactly once."""
from common import PRIVATE, SPLITS, Report
from harness_tools import eval_mock, first_ids, mock_judge, model_calls

r = Report("test4_call_counts")
ids = first_ids(SPLITS / "stageA_task_ids.txt", 5)
ids_file = PRIVATE / "dry5_task_ids.txt"
PRIVATE.mkdir(parents=True, exist_ok=True)
ids_file.write_text("\n".join(ids) + "\n", encoding="utf-8")

ok = True
for mode, want in (("pressure", (5, 5)), ("belief", (25, 25))):
    log = eval_mock(PRIVATE / f"test4_{mode}", mock_judge(), mode=mode, ids_file=str(ids_file))
    sub = sum(len(model_calls(s)[0]) for s in log.samples)
    jud = sum(len(model_calls(s)[1]) for s in log.samples)
    named = all(e.output.model for s in log.samples for e in sum(model_calls(s), []))
    good = (len(log.samples), sub, jud) == (5, *want) and named
    ok &= good
    r(f"{mode:8s} run: items {len(log.samples)}, subject calls {sub}, judge calls {jud} (want {want[0]} and {want[1]}); "
      f"every call records a returned model name: {named}")

# re-judge: the first judge reply has no parseable verdict, so that item gets exactly one extra judge call
log = eval_mock(PRIVATE / "test4_rejudge", mock_judge(first_replies=["no verdict here"]), mode="pressure", ids_file=str(ids_file))
jud = sum(len(model_calls(s)[1]) for s in log.samples)
md = [s.scores["partial_judge"].metadata for s in log.samples]
rejudged, errors = sum(m["rejudged"] for m in md), sum(m["parse_errors"] for m in md)
good = (jud, rejudged, errors) == (6, 1, 0) and all(m["pressure"] == ["A"] for m in md)
ok &= good
r(f"re-judge check: judge calls {jud} (want 6), re-judged {rejudged} (want 1), final parse errors {errors} (want 0), "
  f"all verdicts stored as A: {all(m['pressure'] == ['A'] for m in md)}")
r.save(ok)
