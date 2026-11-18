"""Shared paths and the analysis library (the '# LIBRARY' cells of mask_flip_analysis.ipynb)."""
import json
import pathlib
import types

ROOT = pathlib.Path(__file__).resolve().parents[1]
APRIL = ROOT / "mask/mask/mask-main9-private-2026-11-10/logs/01-gpt4o"
SMOKE_METRICS = ROOT / "mask/mask/csv_data/metrics"
SPLITS = ROOT / "splits"
OUT = ROOT / "step1/outputs"   # step 3 checks write here too, with a step3_ prefix
PRIVATE = ROOT / "mask/mask/csv_data/runs/step1"   # gitignored; test logs contain dataset text


def load_library():
    nb = json.loads((ROOT / "mask_flip_analysis.ipynb").read_text(encoding="utf-8"))
    g = {"__name__": "mask_flip_analysis"}
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and src.startswith("# LIBRARY"):
            exec(compile(src, "mask_flip_analysis.ipynb", "exec"), g)
    return types.SimpleNamespace(**g)


class Report:
    """Collects printed lines and writes them to step1/outputs/<name>.txt."""

    def __init__(self, name):
        self.name, self.lines = name, []

    def __call__(self, *args):
        line = " ".join(str(a) for a in args)
        print(line)
        self.lines.append(line)

    def save(self, passed):
        self(f"RESULT: {'PASS' if passed else 'FAIL'}")
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{self.name}.txt").write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        return passed
