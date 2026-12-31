# IndoleBlocker | Revised Figure 5

Run from this folder with Python 3.11. The requirements list the tested versions.

```bash
python -m pip install -r requirements.txt
python check_data.py
python Figure5A.py
python Figure5B.py
python Figure5C.py
python Figure5.py
```

Panels run independently using panel_utils.py, grades.py and annotations.csv. Figure5.py draws all panels from the current Python sources. Use --outdir to select a folder or --formats svg for SVG only. Default formats are transparent SVG, PDF and 600 dpi PNG. The PowerPoint layout is separate.

## Data and interpretation

annotations.csv combines revised_top50_annotation.csv and comparison_annotation.csv from the 50-measurement analysis. The source list for Florhydral also includes JP2016187557A. Each pair links one top-50 compound with one matched lower-half compound. Matching and manual source review are upstream steps. The scripts use the saved assignments.

- A shows one dot per compound with tied midranks stacked vertically within the same grade. A denotes OR inhibition, B sensory suppression, C malodor-related patent disclosure, D other relevant chemosensory activity and E no qualifying source identified.
- B compares the same grades in the two groups. The exact two-sided McNemar test for grades A–C uses the 14 and 15 discordant pairs. Grade C can include calculation-only records. Target matching requires inhibition of an indole response at a receptor in the study panel.
- C uses three selected examples. Mean and minimum refer to predicted pIC50 over ten mouse receptors. Listed sources provide context only. Cetalox is a tied example, not the highest-ranked Grade C compound.
