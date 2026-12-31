"""Frozen inputs and estimators for the revised indole analysis."""

from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

root = Path(__file__).resolve().parent
out = root / "generated"
out.mkdir(exist_ok=True)
audit = pd.read_csv(root / "audit.csv")
d = (
    audit[audit.primary50]
    .sort_values(["patent_row", "receptor"])
    .reset_index(drop=True)
)
assert len(d) == 50 and len(audit) == 170
np.testing.assert_allclose(d.pIC50, 6 - np.log10(d.IC50_uM), atol=1e-12, rtol=0)
source = pd.read_csv(
    root.parent / "data/Supplementary_Table_S1_curated_patent_OR_antagonist_dataset.csv"
)
rs = (
    source[source.receptor.isin(d.receptor)]
    .drop_duplicates("receptor")
    .sort_values("receptor")
)
seq = rs.receptor_sequence.tolist()
r = np.searchsorted(rs.receptor, d.receptor)
a = np.array(
    [[s.count(x) / len(s) for x in "ACDEFGHIKLMNPQRSTVWY"] for s in seq], dtype="f"
)
E = np.load(root / "esm2.npy")
assert E.shape == (10, 320)
c = d.patent_row.to_numpy()
rows, idx, inv = np.unique(c, return_index=True, return_inverse=True)
mols = [Chem.MolFromSmiles(x) for x in d.standardized_SMILES]
assert [Chem.MolToInchiKey(x) for x in mols] == d.InChIKey.tolist()
assert d.InChIKey.str[:14].nunique() == len(rows) == 12
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fps = [gen.GetFingerprint(mols[i]) for i in idx]
S = np.array([DataStructs.BulkTanimotoSimilarity(x, fps) for x in fps])
X = np.asarray(fps, dtype="f")[inv]
Y = d.pIC50.to_numpy()
sets = {
    50: np.arange(50),
    **{n: np.flatnonzero(d[f"include{n}"]) for n in (41, 47, 38)},
}
assert all(len(v) == k for k, v in sets.items())


def groups(ix, g):
    return [(ix[g[ix] != v], ix[g[ix] == v]) for v in np.unique(g[ix])]


def model(t):
    if t == "RF":
        return RandomForestRegressor(
            n_estimators=500, max_features="sqrt", random_state=42, n_jobs=1
        )
    if t == "GBR":
        return GradientBoostingRegressor(
            n_estimators=500, learning_rate=0.05, max_depth=2, random_state=42
        )
    return make_pipeline(StandardScaler(), SVR() if t == "SVR" else Ridge(alpha=1))


def mat(k, tr, perm):
    if k == "C":
        return X
    if k == "R":
        return a[r]
    if k == "ID":
        return np.c_[X, (r[:, None] == np.unique(r[tr])).astype("f")]
    return np.c_[X, (a if k == "A" else E)[perm[r]]]


algs = ["GBR", "RF", "SVR", "Ridge"]
names = [k + "_" + t for k in ["C", "ID", "A", "E"] for t in algs]
