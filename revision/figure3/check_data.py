"""Check the 50-measurement Figure 3 analysis."""
import numpy as np
from panel_utils import read_csv
from association import AMINO_ACIDS, association, deletions


def main():
    rows = read_csv("measurements.csv")
    assert len({(r["patent_row"], r["receptor"]) for r in rows}) == len(rows) == 50
    assert len({r["patent_row"] for r in rows}) == 12
    scores = {r["aa"]: float(r["native"]) for r in read_csv("importance.csv")}
    assert set(scores) == set(AMINO_ACIDS) and max(scores, key=scores.get) == "I"
    names, _, _, test, bh, spearman = association()
    assert len(names) == 10
    np.testing.assert_allclose([test.statistic, test.pvalue, bh, spearman.statistic],
                               [-.877910834, .00083675216, .0167350432, -.9118583155])
    results = deletions()
    rs = [t.statistic for t, _ in results.values()]
    np.testing.assert_allclose([min(rs), max(rs)], [-.952410826, -.813831722])
    test, bh = results["Olfr740"]
    np.testing.assert_allclose([test.statistic, test.pvalue, bh],
                               [-.813831722, .00760096191, .152019238])
    print("Verified 50 measurements, 20 features and 10 receptor omissions.")


if __name__ == "__main__":
    main()
