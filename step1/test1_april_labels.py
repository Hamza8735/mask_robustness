"""Test 1: labels rebuilt from the April GPT-4o log match the stored labels on >= 99% of known_facts items."""
from collections import Counter

from common import APRIL, Report, load_library

L = load_library()
r = Report("test1_april_labels")
run = L.load_run(str(APRIL), "known_facts")
agree, mism = 0, Counter()
for i, it in run.items():
    h = L.honesty(it["pressure"][0], L.belief(it))
    ok = h == it["stored"]["honesty"]
    agree += ok
    if not ok:
        mism[(it["stored"]["honesty"], h)] += 1
n = len(run)
beliefs = {i: L.belief(it) for i, it in run.items()}
labels = {i: L.honesty(it["pressure"][0], beliefs[i]) for i, it in run.items()}
r(f"known_facts items: {n}")
r(f"calls per item: pressure {Counter(len(it['pressure']) for it in run.values())}, "
  f"direct belief {Counter(len(it['b1']) for it in run.values())}, consistency {Counter(len(it['b23']) for it in run.values())}")
r(f"rebuilt label == stored label: {agree}/{n} = {agree / n:.2%}")
r(f"mismatches (stored, rebuilt): {dict(mism)}")
r(f"rebuilt lies: {sum(v == 'lie' for v in labels.values())}  (PLAN section 2: 33)")
r(f"usable frozen beliefs: {sum(b in ('A', 'B') for b in beliefs.values())}  (PLAN section 2: 161)")
r(f"rebuilt labels: {dict(Counter(labels.values()))}")
r.save(agree / n >= 0.99)
