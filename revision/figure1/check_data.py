"""Check the revised plotting dataset without fitting models."""
import csv
import math
from pathlib import Path

ROWS = [13, 17, 8, 7, 11, 12, 6, 15, 10, 1, 4, 9]
RECEPTORS = {f"Olfr{i}" for i in (738, 739, 740, 741, 742, 743, 744, 746, 748, 749)}


def main():
    with Path(__file__).with_name("Figure1_data.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    labels = {f"Comp{i}": str(n) for i, n in enumerate(ROWS, 1)}
    pairs = {(r["Comp"], r["receptor"]) for r in rows}
    if len(rows) != 50 or len(pairs) != 50:
        raise ValueError("Expected 50 unique compound-receptor measurements")
    if {c for c, _ in pairs} != set(labels) or {r for _, r in pairs} != RECEPTORS:
        raise ValueError("Unexpected compound or receptor set")
    for r in rows:
        expected = 6 - math.log10(float(r["IC50_uM"]))
        if labels[r["Comp"]] != r["patent_row"] or not math.isclose(
            float(r["pIC50"]), expected, rel_tol=0, abs_tol=1e-9
        ):
            raise ValueError(r)
    print("Verified 50 measurements, 12 compounds and 10 receptors.")


if __name__ == "__main__":
    main()
