# Variable definitions: code check (Task plan #4, Noor 1 Nov point 3A)

Checked on 2026-11-04 against the dataset codebook and README (`docs/hf/CODEBOOK.md`, `docs/hf/README.md`, copied from the Hugging Face repo `APAL-SEU/AVI-Personality`, revision `5842a02`) and against the columns our code actually reads (`03_evaluate`, `06_behaviour_analysis`, `07_task3_h2`, `09_h1_calibration`).

## Label sources

| Columns | Meaning | Who rated | What they watched | Scale | Used in our analyses |
|---|---|---|---|---|---|
| `p_H_observer`, `p_X_observer`, `p_A_observer`, `p_C_observer` | Observer HEXACO, targeted questions | Trained raters (codebook); README: "trained psychologists". Values are published rater aggregates | The 4 personality-targeted questions (q3 H, q4 X, q5 A, q6 C). E and O not rated | 1–5 BARS, one decimal | **H1 ground truth** (`p_X`, `p_C`); H2 T3a; covariates in T3c; predictors in T3d–T3f |
| `g_H/E/X/A/C/O_observer` | Observer HEXACO, generic questions | Same BARS raters | The 2 generic questions (q1, q2) | 1–5 BARS | H2 T3a only (the only observer source for E and O) |
| `H/E/X/A/C/O_self` | Self-reported HEXACO | The participant | (questionnaire, not the videos) | 1–5; domain score = mean of 4 facet ratings (codebook) | H1 self-report comparison (`X_self`, `C_self`); H2 T3a |
| `mean_rating_Integr` | Integrity: inspires trust, treats others fairly, ethical standards | Professional recruiters | All 6 questions | 1–5 BARS | H2 outcome |
| `mean_rating_Colleg` | Collegiality: interest in others, willingness to adapt to help colleagues | Professional recruiters | All 6 questions | 1–5 BARS | H2 outcome |
| `mean_rating_Soc_vers` | Social versatility: adapts behaviour across social / organisational settings | Professional recruiters | All 6 questions | 1–5 BARS | H2 outcome |
| `mean_rating_dev_orient` | Development orientation: effort to grow skills and professional quality | Professional recruiters | All 6 questions | 1–5 BARS | H2 outcome |
| `mean_rating_hirea` | **Overall interview performance / hireability** for the management-traineeship role | Professional recruiters | All 6 questions | 1–5 BARS | H2 outcome, reported as "Interview performance" |

## Findings

1. **`mean_rating_hirea` = Interview performance: confirmed.** The codebook defines it as "Overall interview performance / hireability for the management-traineeship role", rated by professional recruiters after all six questions. Our label "Interview performance" is correct. In the paper, write "interview performance (hireability)" once, so both terms are visible.
2. **Three different evaluator groups:**
   - self-report: participants;
   - observer personality: trained raters / psychologists;
   - competencies: professional recruiters.

   Observers and recruiters watched the same recordings (observers p: q3–q6; observers g: q1–q2; recruiters: all six). This is the shared-method point Noor raised.
3. **Discrepancy to flag (does not change any result):** the README says "HEXACO-100 self-reports", while the codebook describes the self-scores as "Participant BARS self-ratings … mean of its four facet ratings". The methods section should cite the dataset paper for the exact self-report instrument. **To check with Dr Mosanya / the dataset paper.**
4. **Not documented in the release:** the number of raters per source and their agreement. The codebook only says "published rater aggregates". The paper should state this as a limitation, not guess a number.
5. **Missing values (as in the code):** 2 Training participants have no competency ratings, so the competency analyses use n = 644. 1 Training participant has no `g_*` scores. All analyses drop missing rows per pair or per model; no imputation of labels.
6. **Code check:** every analysis reads exactly the columns above. H1 uses `p_X_observer` / `p_C_observer` and `X_self` / `C_self`. H2 uses all 16 HEXACO columns × the 5 `mean_rating_*` columns (T3a). The covariates and predictors are `p_H/X/A/C_observer` (T3c–T3f). No demographic or cognitive-ability columns are used in Tasks 1–3.
