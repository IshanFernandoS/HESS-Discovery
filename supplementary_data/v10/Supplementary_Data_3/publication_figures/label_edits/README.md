# Figure label and viewport edits

These scripts reproduce the presentation changes to existing plots. Run:

    python clean_figure_labels.py --project figure_label_sources --output label_outputs

The source display assets are retained unchanged in figure_label_sources. The script removes content outside the two Figure S3 viewports, changes the literature label to Wang20 no Cr and uses Joint-selection index consistently. It does not recalculate scientific results.

The archive's main README gives the two additional commands for the sample/base-composition labels and the Figure 1A legend. Their inputs are in terminology_sources and figure1_source. The earlier labels remain in these inputs so the corrections can be reproduced; use the generated outputs or the V10 manuscript figures for the current presentation.
