# H2 statistical review (Task plan #9, Noor 1 Nov point 3B–C)

Reviewed on 2026-11-04. Code: `notebooks/07_task3_h2.py`, cells T3a–T3f. Outputs: Drive `ICT302/eval/task3/`.

## 1. Checks of the implementation

| Analysis | Method as implemented | Check | Verdict |
|---|---|---|---|
| T3a HEXACO ↔ competencies | Pearson r; 95% CI by Fisher z (SE = 1/√(n−3)); BH-FDR over the 80 pairs | Reproduces the October H2a exactly (65/80, r up to .42) with independent code in `03_evaluate` | Correct |
| T3b features ↔ competencies | Spearman ρ (features are skewed shares); CI by Fisher z with the Fieller et al. (1957) SE √(1.06/(n−3)); BH-FDR over 65 pairs | Same values as the earlier `06` analysis, which used `scipy.stats.spearmanr` | Correct |
| T3c partial correlations | Spearman partial: rank all variables, regress feature ranks and competency ranks on the ranks of observer H, X, A, C, correlate the residuals; t-test with n − 2 − k df; CI with SE √(1.06/(n−3−k)); BH-FDR over 65 pairs | Standard rank-based partial correlation; df and SE account for the k = 4 covariates; synthetic test recovers a planted effect | Correct |
| T3d prediction | Ridge on standardised predictors; alpha from {0.1 … 10,000} by Validation RMSE; refit on Training + Validation; scored once on Testing (n = 130); r CI from 2,000 bootstrap resamples | Same protocol as H1 (Task 2), which Mahsa and Sacaria reproduced independently | Correct |
| T3e / T3f incremental value | ΔR² = R²(HEXACO + features) − R²(HEXACO) on Testing; paired bootstrap (both models scored on the same 5,000 resamples); one-sided p = share of resamples with ΔR² ≤ 0; Holm over the 5 competencies | Paired resampling keeps the comparison within the same participants | Correct, with the caveats below |

Caveats for the paper:
- **What the bootstrap covers.** It resamples Testing participants only, so the CIs show test-set sampling uncertainty, not the variability of model fitting. This is common practice, but it should be stated.
- **The bootstrap p-value.** It is a percentile-based approximation, not an exact test.
- **T3e vs T3f.** T3e and T3f use different bootstrap draws, so their p-values differ slightly: Interview performance Holm p .074 in T3e vs .096 in T3f. **Report T3f** as the final table. It has the same models and adds R² CIs for every model. The conclusion does not change.
- **Missing labels.** No label imputation. The 22 participants with a never-observable behaviour have that feature filled with the Training median.

## 2. Full-sample association vs held-out prediction (wording for the Methods)

- **Associations: T3a, T3b, T3c.** They use **all participants** (n = 643–646). They describe how strongly two measures co-vary in the sample. No model is fitted, so there is no train/test distinction. They answer "are these related?". They are descriptive, and FDR controls the false discovery rate across each table.
- **Predictions: T3d, T3f.** A model is fitted on Training (+ Validation for alpha) and evaluated **once on the held-out Testing participants** (n = 130). They answer "does this information generalise to new candidates?". This is the test of whether behavioural features add information beyond observer-rated personality.
- **Why the two can disagree.** A small association can be significant in 644 participants but too weak to improve prediction for 130 new ones. That is exactly the pattern in H2.

## 3. Final incremental-prediction table (T3f, Testing n = 130)

| Competency | Features r | HEXACO r | HEXACO + features r | R² HEXACO | R² HEXACO + features | ΔR² [95% CI] | p (Holm) |
|---|---|---|---|---|---|---|---|
| Integrity | .17 [.05, .27] | .35 [.21, .48] | .36 [.23, .48] | .112 | .107 | −.005 [−.064, .046] | 1.000 |
| Collegiality | .19 [−.04, .40] | .45 [.30, .59] | .45 [.28, .59] | .199 | .193 | −.006 [−.098, .069] | 1.000 |
| Social versatility | .32 [.14, .47] | .46 [.27, .61] | .51 [.35, .64] | .203 | .257 | .054 [−.008, .111] | .172 |
| Development orientation | .29 [.11, .44] | .49 [.34, .61] | .50 [.38, .62] | .237 | .253 | .016 [−.032, .072] | .881 |
| Interview performance | .32 [.16, .47] | .47 [.32, .60] | .52 [.38, .64] | .211 | .267 | .057 [.003, .121] | .096 |

R² CIs for each model are in `t3f_incremental_final.csv` / `.tex`.

## 4. Interpretation (proposed, to agree with Dr Mosanya)

1. **Supported.** Observer-rated personality is associated with all five recruiter-rated competencies: 65 of 80 pairs are significant after FDR, r up to .42. It predicts competencies on held-out participants (r = .35–.49).
2. **Supported, small effects.** Several observable behaviours are associated with competency ratings in the full sample (18 of 65 pairs, |ρ| ≤ .16). 11 of these associations remain after controlling for observer-rated personality.
3. **Not supported (exploratory only).** Adding behavioural features to observer-rated personality does not significantly improve held-out prediction after Holm correction. The largest gains are for Interview performance (ΔR² = .057, uncorrected CI excludes 0) and Social versatility (.054). Report them as exploratory signals for future work.
4. **How to read the behaviour effects.** Following Noor's note, behaviours such as a lowered head or self-touch must not be read as indicators of low integrity or poor performance. They may reflect how candidates are **perceived** in asynchronous interviews (impression formation, nonverbal cues, possible rater bias). That interpretation belongs to Dr Mosanya's section.
