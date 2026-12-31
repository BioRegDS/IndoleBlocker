"""Compute the exploratory Ile association and receptor-deletion results."""
from collections import defaultdict

import numpy as np
from scipy.stats import false_discovery_control, pearsonr, spearmanr

from panel_utils import read_csv

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def association(excluded=None):
    # Drop first: no excluded observation may enter a compound mean.
    data = [r for r in read_csv("measurements.csv") if r["receptor"] != excluded]
    grouped = defaultdict(list)
    for row in data:
        grouped[row["patent_row"]].append(float(row["pIC50"]))
    means = {k: np.mean(v) for k, v in grouped.items()}
    centered = defaultdict(list)
    for row in data:
        centered[row["receptor"]].append(float(row["pIC50"]) - means[row["patent_row"]])
    names = sorted(centered)
    response = np.array([np.mean(centered[k]) for k in names])
    composition = {r["receptor"]: r for r in read_csv("composition.csv")}
    aac = np.array([[float(composition[k][a]) for a in AMINO_ACIDS] for k in names])
    tests = [pearsonr(x, response) for x in aac.T]
    adjusted = false_discovery_control([test.pvalue for test in tests], method="bh")
    i = AMINO_ACIDS.index("I")
    return names, aac[:, i], response, tests[i], adjusted[i], spearmanr(aac[:, i], response)


def deletions():
    return {name: association(name)[3:5] for name in association()[0]}
