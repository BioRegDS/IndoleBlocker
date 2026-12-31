# Receptor-Aware Machine Learning for Predicting Olfactory Receptor Antagonism and Prioritizing Fragrance Compounds for Indole Odor Control

This repository contains the data, analysis code and figure scripts for our study of indole-responsive mouse olfactory receptors. The primary analysis uses 50 measurements from 12 compounds and 10 receptors. Screening ranks prioritize compounds for experimental testing. Predicted potency alone does not establish broad-spectrum inhibition.

## Reproduce the analysis

Run from the repository root with Python 3.11. The commands below use the pinned Linux environment and four workers. Use 1 for serial execution.

```bash
conda env create -f environment.yml
conda activate odorblock
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python src/validate.py 4
python src/screen.py 4
python src/check.py
```

The three commands write to [results/](results/). Run them in order. The supplied results are reference outputs and can be regenerated without downloading model weights. To check the tables against the supplementary workbook distributed with the paper, pass the path to the workbook:

```bash
python src/check.py /path/to/Supplementary_Tables.xlsx
```

## Inputs

- `data/dataset.csv` transcribes S1 (WO2019101821A2, Tables 22–23). Of 170 pairs, 81 dashes are unresolved and 39 numerical measurements were excluded. No missing response is imputed. The 50 included measurements use pIC50 = 6 − log10(IC50 in µM). Preserve row order and numeric precision when reading the CSV.
- `data/receptors.csv` gives the ten receptor sequences and RefSeq identifiers. AAC is the fraction of each residue in the full sequence. `data/esm2.npy` contains one 320-dimensional vector per receptor in lexicographic order. The vectors were obtained from `facebook/esm2_t6_8M_UR50D` in evaluation mode by taking the mean of the final hidden states across residues, excluding special tokens. To compare the vectors with a fresh CPU calculation, run `python src/check_embeddings.py` (requires cached weights or network access). Small floating-point differences are possible. The analysis always loads the supplied vectors.
- `data/ifra/ifra_pubchem_raw.csv` contains 2,514 IFRA-derived PubChem records. RDKit fragment selection, normalization and deduplication yield 2,500 structures. We exclude 41 exact matches to the wider patent collection (`data/patent_structures.csv`) and five additional connectivity or fingerprint matches to the training set. The screening set has 2,454 compounds. The structure list is used for exclusion only.
- The input files under `src/figures/` support independent panel rendering. The manual literature and patent annotations in `src/figures/figure5/annotations.csv` are held fixed when recomputing the matched pairs and statistics.

## Analysis and outputs

1. `python src/validate.py 4` fits the 16 primary LORO models, baselines, grouped holdouts, structural sensitivity sets and maximum-inhibition analyses. See `results/metrics.csv` and `predictions.csv`. C = fingerprints, ID = fingerprints plus receptor identity, A = fingerprints plus AAC, E = fingerprints plus ESM-2, R = AAC alone. B0.5 etc. indicate Butina similarity thresholds. Model selection and evaluation share folds. Intervals use 2,000 grouped bootstrap replicates.
2. `python src/screen.py 4` refits the fixed A_GBR model, checks the 24,540 primary predictions, and computes midranks, similarity, 12 compound deletions and 200 compound bootstrap samples in `results/screen.csv`.
3. `python src/check.py` runs all panel checks and creates `results/holdouts.csv`, `isoleucine.csv` and `pairs.csv`. The workbook comparison is optional and read-only.

| Measurements | Omitted patent rows | LORO RMSE | LOCO RMSE | Primary top 50 retained |
|---:|---|---:|---:|---:|
| 50 | None | 0.362 | 0.447 | 50 |
| 41 | 1 (trans racemate) | 0.356 | 0.397 | 10 |
| 47 | 4 (provisional amyl phenylacetate structure) | 0.397 | 0.480 | 41 |
| 38 | 1 and 4 | 0.367 | 0.433 | 4 |

The default check repeats selection over all 16 models using the saved 1,000 sets of permutation RMSEs. Four meet or exceed the observed improvement (P = 5/1001). For a full refit, run `python src/validate.py 4 --permutations`. This separate, computationally expensive step jointly permutes AAC and ESM-2 assignments with seed 42 and checks all eight sequence-dependent scores per permutation. The eight sequence-independent scores remain fixed.

## Figures

The [composites](figures/) show the outputs of the plotting scripts. Each panel folder has a README and independent panel scripts. For example, `python src/figures/figure4/Figure4D.py --formats svg --outdir figures` draws panel 4D. To render the five composites from the frozen plotting inputs:

```bash
for i in 1 2 3 4 5; do
  python src/figures/figure$i/Figure$i.py --formats png --outdir figures
done
```

- [Figure 1](src/figures/figure1/) — measurements and patent row labels.
- [Figure 2](src/figures/figure2/) — internal comparison and permutation test.
- [Figure 3](src/figures/figure3/) — receptor exclusions precede compound centering. BH adjustment covers 20 amino acids. The isoleucine association is exploratory.
- [Figure 4](src/figures/figure4/) — 13 entries including boundary ties. Mean and median rank tests give P = 0.0181 and 0.0555. The top-40% analysis was post hoc.
- [Figure 5](src/figures/figure5/) — contextual Grades A–C occur in 19/50 versus 20/50 matched compounds (exact McNemar P = 1.00). Predicted potency does not establish maximum inhibition.

## Sources

The indole activity data are from [WO2019101821A2](https://patents.google.com/patent/WO2019101821A2/en). The wider structure collection also uses [WO2019008089A1](https://patents.google.com/patent/WO2019008089A1/en). Patent curation used ChatGPT assistance. Original source materials remain subject to the terms of their providers.

## Author

**BioRegDS**  
Data Science Unit, Department of Biological Regulation
