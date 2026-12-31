# IndoleBlocker | Revised Figure 4

Use Python 3.11 and the tested versions in requirements.txt. Run from this folder.

```bash
python -m pip install -r requirements.txt
python check_data.py
python Figure4A.py
python Figure4B.py
python Figure4C.py
python Figure4D.py
python Figure4_key.py
python Figure4.py
```

Each panel can be rendered independently. Keep the two helper modules and CSV together with the scripts. Figure4.py draws all components directly from the Python sources. Use --outdir to specify an output folder and --formats svg for transparent SVG alone. Default formats are 600 dpi PNG, PDF and SVG. The PowerPoint layout is separate.

## Inputs and interpretation

- A shows the primary 50-measurement workflow with editable labels. LORO-CV was used for internal model comparison.
- screening.csv joins the primary rows of screening_predictions.csv and ranking_metrics.csv by PubChem CID in the original screening order. These are saved predictions of the fixed fingerprint-plus-AAC GBR model. This package does not refit the model.
- B plots the arithmetic mean predicted pIC50 over ten mouse receptors against descending midrank. The four reference compounds provide context for the ranking.
- C samples four distinct compounds per draw, 100,000 times, using NumPy default_rng(42). Preserve CSV row order for exact replication. Lower tails apply to mean and median ranks. The post hoc top 40% uses the upper tail for both the permutation and hypergeometric tests. Permutation probabilities use the plus-one correction.
- D includes all ties at position ten. Comp numbers identify candidates only within Figure 4. Display order within ties follows the source table. The left parentheses give midranks. The right parentheses count predicted pIC50 values at least 4 out of ten. This descriptive count cannot establish maximum inhibition. The candidate key lists PubChem titles.

The check script recalculates means, ranks, receptor counts and reference tests from the supplied data.
