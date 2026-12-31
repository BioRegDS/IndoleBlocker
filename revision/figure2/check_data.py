"""Validate the inputs and key numbers of the revised Figure 2."""
import numpy as np
from panel_utils import MODELS, pooled_rmse, read_csv
from Figure2A import ORDER
from Figure2C import differences
from Figure2D import test_statistic


def main():
    data = read_csv("loro_predictions.csv")
    pairs = {(r["patent_row"], r["receptor"]) for r in data}
    assert len(data) == len(pairs) == 50
    assert {r for _, r in pairs} == {f"Olfr{i}" for i in ORDER}
    assert len({i for i, _ in pairs}) == 12
    scores = pooled_rmse()
    assert len(scores) == 16 and MODELS[scores.argmin()] == "A_GBR"
    np.testing.assert_allclose([scores[3], scores.min()], [.6401739494, .3623692647])
    names, delta = differences()
    assert names[delta >= 0].tolist() == ["Olfr749"]
    assert (delta < 0).sum() == 9
    null, observed, p = test_statistic()
    assert len(null) == 1000 and (null <= observed).sum() == 4
    np.testing.assert_allclose([observed, p], [-.2778046847, 5/1001])
    print("Verified 50 observations, 16 models, 10 receptor contrasts and 1,000 permutations.")


if __name__ == "__main__":
    main()
