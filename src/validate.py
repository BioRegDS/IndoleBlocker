"""Grouped validation and optional complete receptor-label randomization."""

import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from rdkit.ML.Cluster import Butina
from model import root, out, d, c, r, sets, groups, S, inv, mat, model, names, Y


def fold(tr, te, models, y, perm):
    scores = {}
    for key in models:
        if key == "mean":
            scores[key] = np.repeat(y[tr].mean(), len(te))
            continue
        k, t = key.split("_")
        M = mat(k, tr, perm)
        reg = model(t).fit(M[tr], y[tr])
        scores[key] = reg.predict(M[te])
        if key == "A_GBR":
            for aa, value in zip(
                "ACDEFGHIKLMNPQRSTVWY", reg.feature_importances_[2048:]
            ):
                scores[aa] = value
    return pd.DataFrame(scores, index=te)


def cv(n, design, g, models, cut=0, endpoint="pIC50", perm=np.arange(10)):
    ix = sets[n]
    ix = ix[d.maximum_inhibition_pct.values[ix] >= cut]
    y = d[endpoint].values
    parts = []
    for tr, te in groups(ix, g):
        if design != "LORO":
            assert not set(c[tr]) & set(c[te])
        part = fold(tr, te, models, y, perm)
        part["group"] = g[te]
        part["max_similarity"] = S[np.ix_(inv[te], inv[tr])].max(axis=1)
        parts.append(part)
    b = pd.concat(parts)
    b["observed"] = y[b.index]
    b["record_id"] = d.record_id.loc[b.index]
    b["n"], b["cv"], b["cutoff"], b["endpoint"] = n, design, cut, endpoint
    return b


def permutation(pair):
    j, p = pair
    b = cv(50, "LORO", r, names[8:], perm=p)
    return dict(
        iteration=j, **b[names[8:]].sub(b.observed, axis=0).pow(2).mean().pow(0.5)
    )


def jobs():
    for n in sets:
        for design, g in [("LORO", r), ("LOCO", c)]:
            models = ["A_GBR"]
            if n == 50:
                models = (
                    names if design == "LORO" else models + ["C_GBR", "A_Ridge"]
                ) + ["mean", "R_GBR"]
            yield n, design, g, models
    for threshold in (0.5, 0.6, 0.7):
        clusters = Butina.ClusterData(
            (1 - S)[np.tril_indices(len(S), -1)],
            len(S),
            1 - threshold,
            isDistData=True,
            reordering=True,
        )
        g = np.zeros(len(c), int)
        for i, cluster in enumerate(clusters):
            g[np.isin(inv, cluster)] = i
        yield 50, f"B{threshold}", g, ["A_GBR"]
    for cutoff in (30, 50, 70):
        yield 50, "LORO", r, ["A_GBR", "C_GBR"], cutoff
    yield 50, "LORO", r, ["A_GBR"], 0, "maximum_inhibition_pct"


def metrics(b):
    keys = [k for k in names + ["mean", "R_GBR"] if k in b]
    err = b[keys].values - b.observed.values[:, None]
    dummy = pd.get_dummies(b.group).values.astype(int)
    G = dummy.shape[1]
    weights = (
        np.random.default_rng(42).multinomial(G, np.ones(G) / G, size=2000) @ dummy.T
    )
    boots = np.sqrt(weights @ (err**2) / weights.sum(axis=1)[:, None])
    rmse = np.sqrt(np.mean(err**2, axis=0))
    for j, key in enumerate(keys):
        yield [
            key,
            rmse[j],
            *np.quantile(boots[:, j], [0.025, 0.975]),
            1 - np.mean(err[:, j] ** 2) / b.observed.var(ddof=0),
        ]
    if "R_GBR" in keys:
        i, j = keys.index("A_GBR"), keys.index("R_GBR")
        yield [
            "A_GBR minus R_GBR",
            rmse[i] - rmse[j],
            *np.quantile(boots[:, i] - boots[:, j], [0.025, 0.975]),
            np.nan,
        ]


if __name__ == "__main__":
    pool = Parallel(n_jobs=int(sys.argv[1]) if len(sys.argv) > 1 else 4)
    if "--permutations" in sys.argv:
        perms = np.random.default_rng(42).permuted(
            np.tile(np.arange(10), (1000, 1)), axis=1
        )
        res = pd.DataFrame(
            pool(delayed(permutation)(pair) for pair in enumerate(perms, 1))
        )
        res.to_csv(out / "permutation_rmse.csv", index=False)
        np.testing.assert_allclose(
            res[names[8:]],
            pd.read_csv(root / "src/figures/figure2/permutation_rmse.csv")[names[8:]],
            atol=1e-10,
            rtol=0,
        )
    else:
        blocks = pool(delayed(cv)(*job) for job in jobs())
        summary = []
        for b in blocks:
            tag = b.iloc[0][["n", "cv", "cutoff", "endpoint"]].tolist()
            summary.extend([*tag, *m] for m in metrics(b))
        pd.DataFrame(
            summary, columns="n cv cutoff endpoint model RMSE low high R2".split()
        ).to_csv(out / "metrics.csv", index=False)
        pd.concat(blocks).to_csv(out / "predictions.csv", index=False)
        primary = blocks[0].sort_index()
        ref = pd.read_csv(
            root / "src/figures/figure2/loro_predictions.csv"
        ).sort_values(["patent_row", "receptor"])
        # Ridge predictions were exported as shortest round-trip float32 decimals.
        for k in names:
            dtype = np.float32 if k.endswith("_Ridge") else np.float64
            np.testing.assert_allclose(
                primary[k].astype(dtype), ref[k].astype(dtype), rtol=0, atol=1e-10
            )
        importance = (
            pd.read_csv(root / "src/figures/figure3/importance.csv")
            .set_index("aa")
            .native
        )
        np.testing.assert_allclose(
            primary.groupby("group")[importance.index].first().mean(), importance
        )
        print("Verified all 16 LORO models and fold-averaged feature importances")
