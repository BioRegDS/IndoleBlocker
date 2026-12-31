"""Screen the IFRA/PubChem library. Refit for every training subset."""

from model import root, out, d, rs, c, Y, a, r, X, sets, gen, fps, model
import numpy as np
import pandas as pd
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit import Chem, DataStructs, RDLogger
from scipy.stats import rankdata
from joblib import Parallel, delayed
import sys

RDLogger.DisableLog("rdApp.warning")


def standardized(smiles):
    mol = rdMolStandardize.FragmentParent(Chem.MolFromSmiles(smiles))
    return Chem.MolToSmiles(rdMolStandardize.Normalizer().normalize(mol))


lib = pd.read_csv(root / "data/ifra/ifra_pubchem_raw.csv")
assert len(lib) == 2514
lib["SMILES_std"] = lib.smiles.map(standardized)
lib = (
    lib.sort_values(["SMILES_std", "pubchem_cid"])
    .drop_duplicates("SMILES_std")
    .reset_index(drop=True)
)
patents = pd.read_csv(root / "data/patent_structures.csv")
overlap = lib.SMILES_std.isin(patents.blocker_SMILES.map(standardized))
assert overlap.sum() == 41
mol = lib.SMILES_std.map(Chem.MolFromSmiles)
keys = mol.map(Chem.MolToInchiKey)
fp = mol.map(gen.GetFingerprint)
sim = np.array([DataStructs.BulkTanimotoSimilarity(x, fps) for x in fp])
keep = ~(overlap | keys.str[:14].isin(d.InChIKey.str[:14]) | (sim.max(axis=1) == 1))
assert len(lib) == 2500 and keep.sum() == 2454
B = np.array(list(fp[keep]), dtype="f")
z = lib[keep][["pubchem_cid", "pubchem_title", "SMILES_std"]].copy()
z["std_key"] = keys[keep]


def predict(ix):
    M = np.c_[X, a[r]]
    reg = model("GBR").fit(M[ix], Y[ix])
    return np.stack(
        [reg.predict(np.c_[B, np.broadcast_to(row, (len(B), len(row)))]) for row in a],
        axis=1,
    )


def ranks(ix):
    return rankdata(-predict(ix).mean(axis=1))


def top(v):
    return v <= np.partition(v, 49)[49]


if __name__ == "__main__":
    pred = predict(sets[50])
    ref = pd.read_csv(root / "src/figures/figure4/screening.csv")
    np.testing.assert_array_equal(z.pubchem_cid, ref.pubchem_cid)
    np.testing.assert_allclose(pred, ref[rs.receptor.tolist()], atol=1e-12, rtol=0)
    z[rs.receptor.tolist()] = pred
    z["mean_rank"] = rankdata(-pred.mean(axis=1))
    z["median_rank"] = rankdata(-np.median(pred, axis=1))
    z["min_rank"] = rankdata(-pred.min(axis=1))
    z["ge4"] = (pred >= 4).sum(axis=1)
    z["top50"] = top(z.mean_rank)
    for n in (41, 47, 38):
        z[f"rank{n}"] = ranks(sets[n])
    for j, row in enumerate(np.unique(c)):
        z[f"row_{row}"] = sim[keep, j]
    omissions = [np.flatnonzero(c != k) for k in np.unique(c)]
    samples = np.random.default_rng(42).choice(np.unique(c), (200, 12))
    jobs = omissions + [
        np.concatenate([np.flatnonzero(c == k) for k in sample]) for sample in samples
    ]
    results = np.array(
        Parallel(n_jobs=int(sys.argv[1]) if len(sys.argv) > 1 else 4, prefer="threads")(
            delayed(ranks)(ix) for ix in jobs
        )
    )
    z["delete_best"] = results[:12].min(axis=0)
    z["delete_worst"] = results[:12].max(axis=0)
    for name, v in [("delete", results[:12]), ("bootstrap", results[12:])]:
        z[name + "_freq50"] = np.mean([top(u) for u in v], axis=0)
    z.to_csv(out / "screen.csv", index=False)
    print("Screened", len(z), "candidates")
