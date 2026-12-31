# IndoleBlocker | Revised Figure 2

This folder reproduces the panels from saved results of the 50-measurement analysis. It does not train models. Use Python 3.11 with NumPy and Matplotlib. The requirements file lists the tested versions.

Run from this directory. All inputs are resolved relative to the scripts.

```bash
python -m pip install -r requirements.txt
python check_data.py
python Figure2A.py
python Figure2B.py
python Figure2C.py
python Figure2D.py
python Figure2.py
```

Each panel can be run independently with panel_utils.py and its input CSV files. Figure2.py assembles the panels from their draw functions. Outputs default to figures/revised/figure2 under the working directory. Use --outdir to choose a destination and --formats svg to export only SVG. Default formats are transparent SVG, vector PDF and 600 dpi PNG. Set MPLBACKEND=Agg on headless systems. The PowerPoint is a separate layout and does not update automatically.

## Inputs and statistics

- A is a diagram of ten leave-one-receptor-out folds. The displayed ordering follows the submitted illustration.
- loro_predictions.csv contains measured pIC50 and out-of-fold predictions from all_predictions.csv (n = 50, cv = LORO). Patent rows refer to Tables 22 and 23 of WO2019101821A2. C denotes fingerprints alone. ID, E and A add receptor one-hot indicators, ESM-2 embeddings and amino acid composition (AAC), respectively. Each representation uses RF, SVR, Ridge and GBR.
- B pools squared errors over all 50 observations before taking the square root. The highlighted minimum is an internal comparison on the same folds used to select the model.
- C compares AAC plus fingerprints with fingerprints only, using GBR. Negative differences favor AAC. Errors are aggregated separately within each held-out receptor.
- permutation_rmse.csv contains eight sequence-dependent RMSEs per permutation from null.csv (n = 50, iteration > 0). The eight sequence-independent scores are fixed. D selects the minimum of all 16 for each permutation and subtracts the fingerprint-only GBR score. The fixed alternatives cap the minimum, which concentrates counts at the right edge. The lower-tail P value is (4 + 1)/(1000 + 1).
