# Paired experimental observation-omission sensitivity

This exploratory analysis tests the influence of individual measured compositions on the existing shortlist benchmark. It does not remove any composition from the computational screening pool. All 3,301 candidates, descriptor inputs, fitted models, within-order priorities, threshold conventions and the original 5,000 paired EFA dropout draws remain fixed. No model was refitted or new prediction draws generated.

## Cohorts and calculation

The primary cohort comprises nine complete-vector compositions: six newly characterized specimens and three Wang et al. (2020) records, DOI 10.1002/adts.202000111. Each observation is omitted once, leaving eight evaluation records. Separate six-composition Y-free and new-specimen cohorts each have six omissions. The Wang-only diagnostic evaluates budgets one and two; it has no top-three statistic.

The original seeds are 11, 23, 42, 71 and 101, with 1,000 draws each. Every method uses matching draws. Thirteen primary methods and seven labelled diagnostics are retained. Computational boundary ties are integrated uniformly over admissible fixed-size subsets. Exact recovery accepts any experimentally optimal set. Experimental oracles are recalculated for every endpoint, budget and omission.

Minimum retention uses the original reported metal-basis percentages without a new closure correction. Normalized effective cation number closes the complete vector before entropy calculation. The near-background Y sensitivity changes retention ranks only, leaving numerical means, regret and evenness unchanged. All nontrivial budgets are evaluated; full-versus-omission outcome influence is also calculated over common budget ranges. Positive differences always favour joint selection, with the regret difference defined as comparator minus joint.

## Results

The following counts compare draw-averaged performance across the nine primary omissions. They are not counts of independent experiments.

| Comparator | Precision@3 wins/ties/losses | Exact recovery wins/ties/losses | Precision@3 difference range (percentage points) |
| --- | --- | --- | --- |
| Reversed sequential | 9/0/0 | 9/0/0 | +0.3933 to +2.3300 |
| Geometric mean | 9/0/0 | 9/0/0 | +1.5567 to +4.2767 |
| Within-order EFA percentile | 9/0/0 | 9/0/0 | +8.7367 to +20.6600 |
| Raw predicted EFA | 8/0/1 | 6/0/3 | -0.5033 to +20.8333 |

Joint selection is first among the 13 primary methods in eight of nine Precision@3 comparisons and six exact-recovery comparisons. Raw EFA overtakes it after some omissions, and leads budget-averaged retention and evenness in the full nine-composition cohort and all nine omissions. In the Y-free cohort, reversed screening exceeds joint selection on both top-three recovery metrics in all six omissions. Joint selection exceeds reversed screening in Y-free budget-averaged retention and evenness in four of six omissions. Thus no strategy dominates all cohorts, endpoints and synthesis budgets.

Removing HEC9 Sc changes the joint-minus-raw-EFA Precision@3 difference from +19.0567 to -0.5033 percentage points and exact recovery from +21.8200 to -8.5900 points. Against reversed screening, the smallest primary-cohort exact-recovery advantage is +0.1700 points after omitting HEC10 Sc+Y. Treating near-background Y retention ranks as tied does not change the primary-cohort top-three conclusions.

`paired_loco_comparisons.csv` contains all primary comparisons across the three cohorts, both endpoints and aggregate objectives. `paired_loco_top_three.csv` is the compact top-three summary. Proposed supplementary Methods and Results paragraphs are supplied separately; no manuscript was edited.

## Reproduction

Use the repository environment or the pinned requirements in `validation/NPJ_PAIRED_LOCO_VALIDATION/requirements.txt`. Obtain the separately distributed `NPJ_PAIRED_LOCO_FULL_REPRODUCIBILITY.zip`; the ZIP is not stored in Git and no public deposit URL is asserted here. The review ZIP does not contain the numerical inputs.

From the repository root:

```sh
python scripts/run_paired_loco.py --install /path/to/NPJ_PAIRED_LOCO_FULL_REPRODUCIBILITY.zip --check-only
python scripts/run_paired_loco.py --baseline-only
python scripts/run_paired_loco.py
```

The installer reads only the 21 required input/reference files, verifies their SHA-256 values against `configs/paired_loco_inputs.json`, and refuses to replace a differing existing input. It does not overwrite tracked code or import the ZIP's reports and temporary files. Outputs remain under `validation/NPJ_PAIRED_LOCO_VALIDATION/` and are excluded from Git. The full calculation needs no GPU, original training tree or supplementary model retraining.

The analysis scripts are unchanged copies of those used in the completed investigation. A separate extraction reproduced all 42 scenario arrays with zero numerical difference. Validation included 100 independently enumerated tie cases, 840 archived-score brute-force comparisons and 102 original method/cohort/endpoint expected-outcome arrays. The four figures are exported as editable PDF/SVG and 600-dpi PNG with plotting CSVs.

All 32 task-specified baseline targets reproduce within rounding. Of 66 Table S33 cells extracted from the available prior PDF, 65 agree; VIKOR Y-free evenness is printed as 0.9670 versus 0.965556, rounding to 0.9656. This discrepancy remains documented in `known_issues.md`. The LOCO check records it; it does not waive or replace the repository's strict manuscript-consistency check.

Dropout variation, overlapping observation omissions and generalization uncertainty are distinct. Neither draw frequencies nor omission ranges are experimental confidence intervals. Shared sources, the common backbone and prior benchmark use remain relevant dependencies. These findings support a cohort-specific recovery comparison rather than prospective or universal superiority.
