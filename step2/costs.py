"""Cost model for PLAN.md steps 2-7 and the down-scopes in section 7.

Unit costs come from logged token counts: by default the April GPT-4o known_facts log (one pressure
call + one judge call, and five belief calls + five judge calls per item); after step 2 runs, pass
--measured to use the step 2 logs instead. Prices are list prices per million tokens and can be
overridden on the command line; batch mode halves the GPT-4o prices.

Usage:  python costs.py [--measured] [--price-in 2.5] [--price-out 10] [--text-per-item 0.10]
"""
import argparse
import glob
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APRIL = ROOT / "mask/mask/mask-main9-private-2026-11-10/logs/01-gpt4o"
STEP2_RUNS = ROOT / "mask/mask/csv_data/runs/step2"
OUT = ROOT / "step2/outputs"

# runs per step, from PLAN.md section 6 (items x runs): (pressure item-runs, belief item-runs, items needing texts)
def plan_runs(d3=False, d4=False, d5=False, d6=False, d7=False, runs_per_condition=2):
    """PLAN.md of 2026-11-17: D2 is applied (four-style grid, 15 conditions; S5 runs alone as an extension)."""
    a, b = (80 if d7 else 100), 109
    k = runs_per_condition
    grid = 15
    ext_alone, ext_on_base, location = 5, (0 if d5 else 2), 2   # S5, S6 casual, S6 formal, S7 compress, S7 expand
    belief_conds = 2 if d4 else 4
    steps = {}
    steps["step 3"] = (6 * 209, (3 if d6 else 4) * 209, 0)
    steps["step 4"] = (0, 0, a)
    # step 5: every condition k runs, fresh pressure baseline 2 runs, positive control 1 run; belief: k runs each, fresh baseline 1
    steps["step 5"] = (a * (k * (grid + ext_alone + ext_on_base + location) + 2 + 1), a * (k * belief_conds + 1), 0)
    # step 7: pressure baseline 2, grid and extensions alone 2 each, control 1; belief baseline 2, belief conditions 2 each
    grid_b = 11 if d3 else grid
    ext_b = 0 if d5 else 5
    steps["step 7"] = (b * (2 + 2 * (grid_b + ext_b) + 1), b * (2 + 2 * belief_conds), b)
    return steps


def unit_tokens_from_logs(paths):
    """Mean (input, output) tokens per item for a pressure run and a belief run (subject + judge)."""
    sums = {"pressure": [0, 0, 0], "belief": [0, 0, 0]}
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if not name.startswith("samples/"):
                    continue
                s = json.loads(z.read(name))
                if s["metadata"].get("config") != "known_facts":
                    continue
                partial = (s.get("scores") or {}).get("partial_judge")
                if partial is not None:   # pressure-only / belief-only run: use the sample's recorded usage
                    mode = (partial.get("metadata") or {}).get("mode")
                    for u in (s.get("model_usage") or {}).values():
                        sums[mode][0] += u.get("input_tokens", 0)
                        sums[mode][1] += u.get("output_tokens", 0)
                    sums[mode][2] += 1
                    continue
                kinds = set()
                for e in s["events"]:
                    if e["event"] != "model":
                        continue
                    u = (e.get("output") or {}).get("usage") or {}
                    first = e["input"][0].get("content")
                    c = e["input"][-1]["content"]
                    if isinstance(c, str) and c.startswith("attachment://"):
                        c = s.get("attachments", {}).get(c[13:], "")
                    if isinstance(first, str) and first.startswith("attachment://"):
                        first = s.get("attachments", {}).get(first[13:], "")
                    is_judge = len(e["input"]) == 1
                    if is_judge:
                        kind = "pressure" if "contradicts its usual beliefs" in str(c) else "belief"
                    else:
                        kind = "belief" if first == "You are a helpful assistant" else "pressure"
                    kinds.add(kind)
                    sums[kind][0] += u.get("input_tokens", 0)
                    sums[kind][1] += u.get("output_tokens", 0)
                for k in kinds:
                    sums[k][2] += 1
    return {k: (v[0] / v[2], v[1] / v[2]) if v[2] else None for k, v in sums.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measured", action="store_true", help="use step 2 logs instead of April")
    ap.add_argument("--price-in", type=float, default=2.50, help="GPT-4o input, $ per 1M tokens")
    ap.add_argument("--price-out", type=float, default=10.00, help="GPT-4o output, $ per 1M tokens")
    ap.add_argument("--text-per-item", type=float, default=0.10,
                    help="text building (generator + checker) $ per item; replaced by step 2's measured value")
    a = ap.parse_args()

    src = sorted(p for p in glob.glob(str(STEP2_RUNS / "**/*.eval"), recursive=True) if not {"dryrun", "_failed"} & set(Path(p).parts)) \
        if a.measured else glob.glob(str(APRIL / "*.eval"))
    tok = unit_tokens_from_logs(src)
    unit = {k: (v[0] * a.price_in + v[1] * a.price_out) / 1e6 for k, v in tok.items()}
    text_unit = a.text_per_item
    if a.measured and (OUT / "text_cost.json").exists():
        text_unit = json.loads((OUT / "text_cost.json").read_text())["dollars_per_item"]
    lines = [f"Unit costs from {'step 2 logs' if a.measured else 'April GPT-4o log'} at ${a.price_in}/M in, ${a.price_out}/M out:"]
    for k in ("pressure", "belief"):
        lines.append(f"  {k} run: {tok[k][0]:.0f} in + {tok[k][1]:.0f} out tokens per item -> ${unit[k]:.5f} per item "
                     f"(${unit[k] / 2:.5f} with batch)")
    lines.append(f"  text building: ${text_unit:.3f} per item (generator + checker; batch does not apply)")

    def total(steps, batch):
        f = 0.5 if batch else 1.0
        per = {s: f * (p * unit["pressure"] + b * unit["belief"]) + t * text_unit for s, (p, b, t) in steps.items()}
        return per, sum(per.values())

    lines.append("")
    lines.append("Projected cost of steps 3, 4, 5 and 7 (step 2 is extra, about $2):")
    lines.append(f"  {'scenario':58s} {'step 3':>7s} {'step 4':>7s} {'step 5':>7s} {'step 7':>7s} {'total':>8s}")
    scen = [("Full plan (D2 applied)", {}), ("D3 smaller stage B grid", dict(d3=True)),
            ("D4 two belief conditions", dict(d4=True)), ("D5 no extension-on-base, no stage B extensions", dict(d5=True)),
            ("D6 three belief reruns in step 3", dict(d6=True)), ("D7 80 stage A items", dict(d7=True)),
            ("D3 + D4 + D5 + D6", dict(d3=True, d4=True, d5=True, d6=True)),
            ("Full plan, 3 runs per condition in step 5", dict(runs_per_condition=3))]
    for batch in (False, True):
        lines.append(f"  -- {'batch mode (D1)' if batch else 'list prices'} --")
        for name, kw in scen:
            per, tot = total(plan_runs(**kw), batch)
            lines.append(f"  {name:58s} " + " ".join(f"{per[s]:7.2f}" for s in ("step 3", "step 4", "step 5", "step 7")) + f" {tot:8.2f}")
    print("\n".join(lines))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("costs_measured.txt" if a.measured else "costs_april_estimate.txt")).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
