# Revised Figure 1 | IndoleBlocker

Run from the repository root in a separate Python 3.11 environment. The local requirements record the tested plotting versions. Existing model environments need no changes.

```bash
python -m pip install -r revision/figure1/requirements.txt
python revision/figure1/Figure1A.py
python revision/figure1/Figure1B.py
python revision/figure1/Figure1C.py
python revision/figure1/Figure1_key.py
python revision/figure1/Figure1.py
python revision/figure1/check_data.py
```

Each command runs independently. Keep the scripts, shared export helper and CSV together. The last plotting command assembles the figure directly from the drawing functions. To update the assembled figure, edit the relevant panel script and rerun Figure1.py.

Outputs default to figures/revised/figure1 under the working directory. Use `--outdir my_folder --formats svg` for transparent PowerPoint panels. The other defaults are a vector PDF and a white-background 600 dpi PNG. Use `MPLBACKEND=Agg` for headless rendering. PowerPoint slides are assembled separately.

| Script | Content |
| --- | --- |
| Figure1A.py | Editable workflow schematic. The structure illustrates Comp3. The sequence is illustrative and the library count of 2,454 is a fixed label. |
| Figure1B.py | Individual pIC50 values with horizontal jitter and receptor medians. |
| Figure1C.py | Compound-by-receptor matrix. White cells have no numerical measurement in this set. |
| Figure1_key.py | Display labels and patent rows. Comp5 and Comp10 have abbreviated labels. |
| Figure1.py | Layout and sizing of the four components. |

## Data

Figure1_data.csv contains the revised primary dataset used for plotting, derived from [WO2019101821A2, Tables 22 and 23](https://patents.google.com/patent/WO2019101821A2/en). Of 170 cells, 89 had numerical values. The structural review excluded 39 measurements, leaving 50 observations for 12 compounds and 10 mouse receptors. Comp10 is a trans racemate and Comp11 has a provisional straight-chain assignment. Comp is the figure label and patent_row is the printed row number. IC50_uM is in micromolar units. The calculation is pIC50 = 6 − log10(IC50_uM). Missing observations are not imputed.

This folder reproduces the revised plot only. It does not rerun model training or replace the original submission data.
