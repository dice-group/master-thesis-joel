"""Collect, print and save the numbers and tables that an analysis reports."""
import json

import numpy as np

from result_analysis.multilingual_moe.data import OUTPUT, ROOT


class Numbers:
    """Reported numbers of one analysis, each with the document location and value it should match.

    >>> numbers = Numbers("coverage_cost")
    >>> numbers.add("Reduction with 32 experts (%)", 82.98, "83")
    >>> numbers.save()
    """

    def __init__(self, name):
        self.name, self.rows = name, []

    def add(self, label, value, reported=""):
        value = value.item() if isinstance(value, np.generic) else value
        self.rows.append(dict(label=label, value=value, reported=reported))
        return value

    def save(self):
        width = max(len(r["label"]) for r in self.rows)
        print(f"\n== {self.name}")
        for r in self.rows:
            shown = f"{r['value']:.4g}" if isinstance(r["value"], float) else str(r["value"])
            print(f"  {r['label']:<{width}}  {shown:>16}   {r['reported']}")
        path = OUTPUT / "numbers" / f"{self.name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.rows, indent=1, default=str) + "\n")
        return path


def save_table(text, name):
    path = OUTPUT / "tables" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"table   {path.relative_to(ROOT)}")
    return path


def save_csv(frame, name):
    """Intermediate results that back the reported numbers (e.g. one row per comparison)."""
    path = OUTPUT / "numbers" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path
