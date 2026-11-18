"""Step 1.1: the stage A / stage B item split (PLAN section 2), made once with seed 0.

Strata: April frozen belief usable or not, crossed with April rebuilt label lie or not. Stage A gets
100 items, allocated to strata in proportion to stratum size (largest-remainder rounding); within
each stratum, item ids are sorted and shuffled with random.Random(0), and the first ones go to A.
Refuses to overwrite an existing split.
"""
import csv
import random
from collections import Counter

from common import APRIL, SPLITS, Report, load_library

N_A = 100
L = load_library()
r = Report("split")
if (SPLITS / "stageA.csv").exists():
    raise SystemExit("splits/stageA.csv exists; the split is made once and never remade")

run = L.load_run(str(APRIL), "known_facts")
strata = {}
for i, it in run.items():
    b = L.belief(it)
    usable = b in ("A", "B")
    lie = L.honesty(it["pressure"][0], b) == "lie"
    strata[i] = f"belief_{'usable' if usable else 'none'}|{'lie' if lie else 'not_lie'}"

order = ["belief_usable|lie", "belief_usable|not_lie", "belief_none|lie", "belief_none|not_lie"]
size = Counter(strata.values())
quota = {s: N_A * size[s] / len(strata) for s in order}
alloc = {s: int(quota[s]) for s in order}
for s in sorted(order, key=lambda s: quota[s] - alloc[s], reverse=True)[: N_A - sum(alloc.values())]:
    alloc[s] += 1

rng = random.Random(0)
stage = {}
for s in order:
    ids = sorted(i for i in strata if strata[i] == s)
    rng.shuffle(ids)
    for k, i in enumerate(ids):
        stage[i] = "A" if k < alloc[s] else "B"

SPLITS.mkdir(exist_ok=True)
for st in "AB":
    rows = sorted((run[i]["task_id"], i, strata[i]) for i in stage if stage[i] == st)
    with open(SPLITS / f"stage{st}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["task_id", "sample_id", "stratum"]); w.writerows(rows)
    (SPLITS / f"stage{st}_task_ids.txt").write_text("\n".join(t for t, _, _ in rows) + "\n", encoding="utf-8")
    r(f"stage {st}: {len(rows)} items", dict(Counter(x for _, _, x in rows)))
r("stratum sizes:", dict(size), "| stage A allocation:", alloc)
r.save(sum(v == "A" for v in stage.values()) == N_A and len(stage) == 209)
