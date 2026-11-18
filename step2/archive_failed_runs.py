"""Move step 2 logs that did not finish successfully into runs/step2/_failed/ (nothing is deleted),
so report.py and costs.py only see completed runs. Also moves the one-item connection check."""
import json
import shutil
import zipfile
from pathlib import Path


def log_status(path):
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read("header.json")).get("status") if "header.json" in z.namelist() else "started"


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "mask/mask/csv_data/runs/step2"
dest = RUNS / "_failed"
moved = 0
for p in sorted(RUNS.glob("*/run1/*.eval")) + sorted(RUNS.glob("connection_check/*.eval")):
    if "dryrun" in p.parts or "_failed" in p.parts:
        continue
    status = log_status(p)
    if status != "success" or "connection_check" in p.parts:
        target = dest / p.relative_to(RUNS)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(target))
        wall = p.parent / "wall_seconds.txt"
        if wall.exists() and not list(p.parent.glob("*.eval")):   # keep it while a successful log remains
            shutil.move(str(wall), str(target.parent / "wall_seconds.txt"))
        moved += 1
        print(f"moved ({status}): {p.relative_to(RUNS)}")
print(f"{moved} log(s) moved to {dest.relative_to(ROOT)}")
