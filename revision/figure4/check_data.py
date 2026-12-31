"""Verify Figure 4 against receptor-level predictions and the reported tests."""
import numpy as np
from scipy.stats import rankdata
from screening import library, references, candidates, rank_tests


def main():
    rows = library()
    assert len(rows) == len({r["pubchem_cid"] for r in rows}) == 2454
    predictions = np.array([[float(v) for k, v in r.items() if k.startswith("Olfr")]
                            for r in rows])
    assert predictions.shape == (2454, 10)
    scores = predictions.mean(axis=1)
    np.testing.assert_allclose(scores, [r["mean"] for r in rows], rtol=1e-12)
    np.testing.assert_array_equal(rankdata(-scores), [r["mean_rank"] for r in rows])
    np.testing.assert_array_equal((predictions >= 4).sum(axis=1), [int(r["ge4"]) for r in rows])
    assert [r["mean_rank"] for r in candidates()] == [1, 2, 3, 4.5, 4.5, 6] + [10]*7
    assert [r["mean_rank"] for r in references(rows)] == [267, 541.5, 713, 471]
    stats = rank_tests(rows)
    assert stats["size"] == 982 and stats["hits"] == 4
    np.testing.assert_allclose([stats[k] for k in ("mean", "median", "permutation", "exact")],
                               [1808/100001, 5549/100001, 2535/100001, .02554779243])
    print("Verified 24,540 predictions, midranks, ties and reference tests.")


if __name__ == "__main__":
    main()
