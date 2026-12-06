# Supplementary Data 3: experimental characterization records

This archive accompanies "Basin-guided joint selection of higher-order carbides: host formation and matrix-cation incorporation". It contains the measured diffraction patterns, matrix-composition summaries, experimental reports and figure code used in version 10.

## Contents

- `raw_xrd/`: six original two-column files, with 2-theta in degrees and measured intensity in counts.
- `data/`: the Table S12 EDS means and standard deviations on the metal-cation basis, plus the sample-to-source mapping.
- `sources/`: experimental reports, the experimental Methods excerpts and the oxygen-mapping record.
- `publication_figures/`: inputs, code and outputs for Figures 2, S18, S19 and S27, with normalization factors.
- `publication_figures/label_edits/`: scripts and original display inputs for the Figure S3 viewport correction and the terminology changes in the other figures.

## Experimental records

`Erik_Experimental_Report_2025.pdf` is the original presentation titled "250815 - Erik Poloni - Sintering of ML-predcted HECs(3).pdf". `Erik_HEC10_Characterization_2026.pdf` is the static export of the June 2026 presentation. `data/sample_source_mapping.csv` relates their sample labels to the manuscript names. The reports are preserved as source records.

`Experimental_Methods_Excerpt_1.pdf` and `Experimental_Methods_Excerpt_2.pdf` contain the experimental procedure written by Erik Poloni. HEC9 and HEC10 followed the same preparation procedure, as confirmed by the authors. `Oxygen_Mapping.pdf` contains the separate elemental-mapping record.

The EDS CSV files contain reported summary values. They are not individual-region measurement exports and do not provide the number of regions per sample or an experimental Y detection limit. Those quantities cannot be reconstructed from the means and standard deviations.

## Reproduce the experimental figures

From the root of this directory, run:

```bash
python -m pip install -r requirements.txt
python publication_figures/update_publication_figures.py --data . --output publication_figures/outputs --previews publication_figures/previews
```

Figures 2, S18 and the full-scan column of S19 normalize each XRD trace by its maximum between 34 and 36 degrees, corresponding to the matrix (111) reflection. The S19 low-angle panels and S27 use original counts. The script does not smooth, resample, subtract background, fit peaks or calculate lattice parameters or phase fractions.

Figure 2 retains the original SEM fields. The 30-micrometre main-panel and 5-micrometre inset scale bars preserve the calibrated lengths. Only the scale-bar and label areas were reformatted. The main XRD panel has no full-intensity inset. An arrow marks the Sc+Y feature above the display range; Figure S27 shows the complete trace.

Figure S18 occupies two pages with three samples per page. The Sc+Y piston curve is taken from page 3 of the HEC10 characterization report. Its curve graphics are preserved; axes and pressure labels are re-typeset for readability. The outputs are `figS_full_experimental_grid_part1.pdf` and `figS_full_experimental_grid_part2.pdf`.

## Reproduce the figure-label corrections

From `publication_figures/label_edits/`, run:

```bash
python clean_figure_labels.py --project figure_label_sources --output label_outputs
python update_figure_labels_v8.py --project terminology_sources --output label_outputs
python update_figure1_label.py --input figure1_source/figure1_before_label_update.pdf --output label_outputs/figures/figure1_current.pdf --font fonts/LiberationSerif-Regular.ttf --manifest label_outputs/figure1_label_change.json --preview label_outputs/figure1_current.png
```

The first command removes material outside the Figure S3 viewports and applies the "Wang20 no Cr" and joint-selection labels. The second applies the sample/base-composition terminology used in Figures 4, S13, S24 and S26. The final command changes the Figure 1A legend from "HEC8 Backbone" to "HEC8 base composition". These edits preserve the plotted measurements and values. The original display inputs intentionally retain their earlier labels so the edits can be reproduced.

The final manuscript figure PDFs are also included in `figures/` in the V10 manuscript-source ZIP. The experimental outputs in this archive match those manuscript assets.

## File verification

`publication_figures/xrd_display_normalization.csv` records the normalization factors. The figure manifests identify source and output hashes. `SHA256SUMS.txt` covers this full archive.

The compact numerical edition retains the numerical data, code and manifests. Its `OMITTED_VISUAL_FILES.json` lists images, report PDFs and display inputs that remain in the full archive. Reproducing assembled experimental figures and label edits requires these full visual inputs.
