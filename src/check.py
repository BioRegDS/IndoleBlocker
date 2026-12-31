"""Check figures, training membership, matched controls and S1–S5."""

import subprocess, sys
import pandas as pd
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import pearsonr, false_discovery_control
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors as D
from model import root, out, audit, d, rs, a, gen


def matched(z):
    z = z.sort_values("pubchem_cid").reset_index(drop=True)
    mol = z.SMILES_std.map(Chem.MolFromSmiles)
    props = ["MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors"]
    for p in props:
        z[p] = mol.map(getattr(D, p))
    fp = list(mol.map(gen.GetFingerprint))
    x = z[z.top50]
    y = z[
        (z.mean_rank > len(z) / 2) & ~z.std_key.str[:14].isin(x.std_key.str[:14])
    ].drop_duplicates(subset="std_key")
    sim = np.array(
        [
            DataStructs.BulkTanimotoSimilarity(fp[i], [fp[j] for j in y.index])
            for i in x.index
        ]
    )
    v = ((z[props] - z[props].mean()) / z[props].std(ddof=0)).values
    cost = (
        np.sqrt(((v[x.index, None, :] - v[y.index][None, :, :]) ** 2).mean(axis=2))
        + 1
        - sim
    )
    i, j = linear_sum_assignment(cost)
    return pd.DataFrame(
        dict(
            top_pubchem_cid=x.pubchem_cid.values[i],
            matched_pubchem_cid=y.pubchem_cid.values[j],
            Tanimoto=sim[i, j],
        )
    )


def compare(ref, actual, keys):
    ref = ref.set_index(keys).sort_index()
    actual = actual.set_index(keys).sort_index()
    pd.testing.assert_frame_equal(
        ref, actual[ref.columns], check_dtype=False, atol=1e-10, rtol=0
    )


def associations():
    comp = (
        pd.read_csv(root / "src/figures/figure3/composition.csv")
        .set_index("receptor")
        .loc[rs.receptor]
    )
    np.testing.assert_allclose(comp, a, rtol=1e-6)
    rows = []
    for drop in [None, *comp.index]:
        v = d[d.receptor != drop].copy()
        v["centered"] = v.pIC50 - v.groupby("patent_row").pIC50.transform("mean")
        for coverage in [1, 2, 5, 8, v.receptor.nunique()]:
            y = (
                v[v.groupby("patent_row").receptor.transform("size") >= coverage]
                .groupby("receptor")
                .centered.mean()
            )
            if len(y) < 3 or y.nunique() < 2:
                continue
            rho, p = pearsonr(comp.loc[y.index].values, y.values[:, None], axis=0)
            j = comp.columns.get_loc("I")
            rows.append(
                [
                    drop,
                    coverage,
                    rho[j],
                    p[j],
                    false_discovery_control(np.nan_to_num(p, nan=1))[j],
                ]
            )
    pd.DataFrame(rows, columns=["excluded", "coverage", "r", "p", "BH"]).to_csv(
        out / "isoleucine.csv", index=False
    )


def main():
    for i in range(1, 6):
        subprocess.run(
            [sys.executable, "check_data.py"],
            cwd=root / f"src/figures/figure{i}",
            check=True,
        )
    for path in [
        "figure1/Figure1_data.csv",
        "figure2/loro_predictions.csv",
        "figure3/measurements.csv",
    ]:
        data = pd.read_csv(root / "src/figures" / path)
        compare(
            data[["patent_row", "receptor", "pIC50"]], d, ["patent_row", "receptor"]
        )
    associations()
    z = pd.read_csv(out / "screen.csv")
    ann = pd.read_csv(root / "src/figures/figure5/annotations.csv")
    pairs = matched(z)
    for prefix, label in [("top", "Top 50"), ("matched", "Matched 50")]:
        sub = ann[ann.group == label].sort_values("pair").reset_index(drop=True)
        np.testing.assert_array_equal(pairs[prefix + "_pubchem_cid"], sub.pubchem_cid)
        compare(
            sub[["pubchem_cid", "mean_rank"]],
            z[z.pubchem_cid.isin(sub.pubchem_cid)],
            "pubchem_cid",
        )
        for col in [
            "pubchem_title",
            "mean_rank",
            "kind",
            "audit_grade",
            "target_matched",
            "calculated_only_ABC",
            "sources",
        ]:
            pairs[prefix + "_" + col] = sub[col]
    pairs["pair"] = np.arange(1, 51)
    pairs.to_csv(out / "pairs.csv", index=False)
    top = z[z.top50].copy()
    top["audit_grade"] = top.pubchem_cid.map(
        pairs.set_index("top_pubchem_cid").top_audit_grade
    )
    top["max_sim"] = top.filter(regex="^row_").max(axis=1)
    assert [sum(top[f"rank{n}"] <= 50) for n in [41, 47, 38]] == [10, 41, 4]
    pred = pd.read_csv(out / "predictions.csv")
    hold = pred.query("cv=='LOCO' and n in [50,41]").merge(
        d[["record_id", "patent_row", "compound"]]
    )
    hold["error"] = hold.A_GBR - hold.observed
    s2 = (
        hold.groupby(["n", "patent_row", "compound"])
        .agg(
            size=("error", "size"),
            RMSE=("error", lambda x: np.sqrt(np.mean(x**2))),
            MAE=("error", lambda x: x.abs().mean()),
            bias=("error", "mean"),
            max_similarity=("max_similarity", "max"),
        )
        .reset_index()
    )
    s2["model"] = "A_GBR"
    s2.to_csv(out / "holdouts.csv", index=False)
    if len(sys.argv) > 1:
        tables = pd.read_excel(sys.argv[1], sheet_name=None, header=1)
        assert len(tables) == 5
        for i, (ref, actual, key) in enumerate(
            zip(
                tables.values(),
                [audit, s2, top, top, pairs],
                [
                    "record_id",
                    ["n", "patent_row"],
                    "pubchem_cid",
                    "pubchem_cid",
                    "pair",
                ],
            ),
            1,
        ):
            compare(ref, actual, key)
            print("Verified S" + str(i))
    print("Verified all 50 matched pairs and screening overlap")


if __name__ == "__main__":
    main()
