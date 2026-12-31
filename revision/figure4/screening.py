"""Read the primary screening results in the original sampling order."""
import numpy as np
from panel_utils import read_csv

REFERENCES = ("Helional", "Cinnamaldehyde", "Lilial", "Bourgeonal")


def library():
    rows = read_csv("screening.csv")
    for row in rows:
        row["mean"] = float(row["mean"])
        row["mean_rank"] = float(row["mean_rank"])
    return rows


def references(rows):
    lookup = {r["positive_control_name"]: r for r in rows if r["positive_control_name"]}
    return [lookup[name] for name in REFERENCES]


def candidates():
    rows = sorted(library(), key=lambda r: (r["mean_rank"], int(r["display_order"])))
    cutoff = rows[9]["mean_rank"]
    return [r for r in rows if r["mean_rank"] <= cutoff]


def rank_tests(rows):
    from scipy.stats import hypergeom
    ranks = np.array([r["mean_rank"] for r in rows])
    n = len(rows)
    top = int(np.ceil(.4*n))
    threshold = np.partition(ranks, top-1)[top-1]
    ref = np.array([r["mean_rank"] for r in references(rows)])
    hits = (ref <= threshold).sum()
    size = (ranks <= threshold).sum()
    rng = np.random.default_rng(42)
    samples = ranks[np.stack([rng.choice(n, len(ref), replace=False) for _ in range(100000)])]
    def p(mask):
        return (1 + mask.sum()) / (1 + len(mask))
    return dict(threshold=threshold, size=size, hits=hits, expected=size*len(ref)/n,
                mean=p(samples.mean(axis=1) <= ref.mean()),
                median=p(np.median(samples, axis=1) <= np.median(ref)),
                permutation=p((samples <= threshold).sum(axis=1) >= hits),
                exact=hypergeom.sf(hits-1, n, size, len(ref)))
