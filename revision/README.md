# Revised analysis

Use the pinned Python 3.11 environment and commands in the [main README](../README.md) from the repository root. The integer argument sets worker count. Use 1 for serial runs. Use the pinned versions for numerical comparisons, particularly for tree fitting, ties and RDKit standardization.

## Inputs

- `audit.csv` transcribes S1 (WO2019101821A2, Tables 22–23). Of 170 pairs, 81 dashes are unresolved and 39 numerical measurements were excluded. No missing response is imputed. The 50 included measurements use pIC50 = 6 − log10(IC50 in µM). Preserve row order and numeric precision when reading the CSV.
- Receptor sequences come from the archived patent CSV in `data/`. Only the ten receptors in the audit are used. The original activity values are superseded by the audit. `esm2.npy` contains the ten frozen 320-dimensional facebook/esm2_t6_8M_UR50D vectors in sorted receptor order. The original embedding procedure is in `src/02_model_validation/01_train_indole_loro_pic50_modelselect.py`.
- Screening starts with the archived 2,500 standardized structures in `results/virtual_screening/library/ifra_screening_library.csv` from 2,514 records. Exclude 41 previous overlaps and five additional connectivity or fingerprint matches. Preserve library order for random sampling.
- The figure folders contain the plotting inputs used for the revision. Grades and sources in `figure5/annotations.csv` are manual annotations. The code recomputes matching and paired statistics from those assignments.

## Recompute and compare

1. `python revision/validate.py 4` fits the 16 primary LORO models, baselines, grouped holdouts, structural sensitivity sets and maximum-inhibition analyses. See `generated/metrics.csv` and `predictions.csv`. C = fingerprints, ID = fingerprints plus receptor identity, A = fingerprints plus AAC, E = fingerprints plus ESM-2, R = AAC alone. B0.5 etc. indicate Butina similarity thresholds. Model selection and evaluation share folds. Intervals use 2,000 grouped bootstrap replicates.
2. `python revision/screen.py 4` refits the fixed A_GBR model, checks the 24,540 primary predictions, and computes midranks, similarity, 12 compound deletions and 200 compound bootstrap samples in `generated/screen.csv`.
3. `python revision/check.py` runs all panel checks and creates `generated/holdouts.csv`, `isoleucine.csv` and `pairs.csv`. To compare the five tables directly, supply the submitted workbook as an optional argument: `python revision/check.py /path/to/Supplementary_Tables.xlsx`. The workbook is read only. All generated files are under `revision/generated/`.

| Measurements | Omitted patent rows | LORO RMSE | LOCO RMSE | Primary top 50 retained |
|---:|---|---:|---:|---:|
| 50 | None | 0.362 | 0.447 | 50 |
| 41 | 1 (trans racemate) | 0.356 | 0.397 | 10 |
| 47 | 4 (provisional amyl phenylacetate structure) | 0.397 | 0.480 | 41 |
| 38 | 1 and 4 | 0.367 | 0.433 | 4 |

The default check repeats selection over all 16 models using the saved 1,000 sets of permutation RMSEs. Four meet or exceed the observed improvement (P = 5/1001). For a full refit, run `python revision/validate.py 4 --permutations`. This separate, computationally expensive step jointly permutes AAC and ESM-2 assignments with seed 42 and checks all eight sequence-dependent scores per permutation. The eight sequence-independent scores remain fixed.

## Figures

Each folder has a README and independent panel scripts. For example, `python revision/figure4/Figure4D.py --formats svg --outdir revision/generated` draws panel 4D. To render the five composites from the frozen plotting inputs:

```bash
for i in 1 2 3 4 5; do
  python revision/figure$i/Figure$i.py --formats svg --outdir revision/generated
done
```

- [Figure 1](figure1/) — measurements and patent row labels.
- [Figure 2](figure2/) — internal comparison and permutation test.
- [Figure 3](figure3/) — receptor exclusions precede compound centering. BH adjustment covers 20 amino acids. The isoleucine association is exploratory.
- [Figure 4](figure4/) — 13 entries including boundary ties. Mean and median rank tests give P = 0.0181 and 0.0555. The top-40% analysis was post hoc.
- [Figure 5](figure5/) — contextual Grades A–C occur in 19/50 versus 20/50 matched compounds (exact McNemar P = 1.00). Predicted potency does not establish maximum inhibition.
