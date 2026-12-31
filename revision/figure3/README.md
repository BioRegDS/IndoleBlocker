# IndoleBlocker | Revised Figure 3

Run from this folder with Python 3.11. The requirements list the tested versions.

```bash
python -m pip install -r requirements.txt
python check_data.py
python Figure3A.py
python Figure3B.py
python Figure3C.py
python Figure3.py
```

Each panel runs independently. Keep the shared modules and CSV files alongside the scripts. Figure3.py combines the drawing functions. Use --outdir to change the destination or --formats svg to create only SVGs. The defaults produce transparent SVG, vector PDF and 600 dpi PNG. The PowerPoint layout is separate.

- A plots the 20 native AAC importance scores from the fitted fingerprint-plus-AAC gradient boosting model (importance.csv, native column of aac_feature_importance.csv for base 50 and GBR). The values are not renormalized over AAC features. The model is not refitted.
- B uses measurements.csv (50 pIC50 measurements, 12 patent rows in WO2019101821A2, Tables 22 and 23) and composition.csv (full-length amino acid fractions for ten mouse receptors). For each compound subtract its mean pIC50, then average the residuals by receptor. The dashed line is a least-squares fit. BH adjustment applies to the 20 two-sided Pearson tests. The Spearman P value is nominal.
- C drops one receptor before computing compound means and response values. Bars show nominal 95% Fisher intervals using nine receptors. BH adjustment is repeated within each subset across 20 amino acids. Feature selection and testing used the same data, so the association is exploratory.
