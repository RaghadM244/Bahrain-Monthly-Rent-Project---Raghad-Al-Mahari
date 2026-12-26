# Experiment Log – Bahrain Monthly Rent Prediction

This log documents the modelling experiments in the order they were carried out, from the first baseline to the final submission. Each entry briefly describes what was changed, why, and what the result showed. Full code, outputs and detailed findings are in `Modelling.ipynb`.

## Evaluation Setup

- **Metric:** Mean Absolute Error (MAE) in BHD, the competition metric. Lower is better. R² is reported as a secondary measure.
- **Holdout validation:** a 75/25 training-validation split with `random_state=42`, kept identical across experiments so that results are directly comparable.
- **Cross-validation (CV):** five-fold cross-validation on the 75% training portion (from Experiment 3 onwards), to check that results are consistent rather than dependent on a single split.
- **Kaggle:** selected models were refitted on the full training data and submitted to the competition.

## Summary of Results

| Exp | Model | Main change | Validation MAE | CV MAE | Kaggle MAE |
|---|---|---|---:|---:|---:|
| 1 | Linear Regression | Baseline: `property_type` + `area_sqm` | 179.13 | – | 181.27 |
| 2 | Linear Regression | Baseline recreated on updated cleaned data | 179.07 | – | 181.15 |
| 3 | Linear Regression | + `bedrooms`, `bathrooms`; pipeline introduced | 162.67 | 164.65 | 163.29 |
| 4 | Linear Regression | Transformations of `area_sqm` (best: Log) | 171.24 | 172.43 | – |
| 5 | Linear Regression | Target transformations (Log completed) | – | 173.96 | – |
| 6 | LR / Ridge / Lasso / ElasticNet | Regularisation on Exp 3 features | 162.62 | – | – |
| 7 | Linear Regression | + `city`, `furnished`, `include_w_e`, listing indicators | 140.93 | 142.08 | 140.62 |
| 8 | Linear Regression | + `area`, `governorate` | 136.53 | 138.40 | 137.60 |
| 9 | Linear Regression | + `agency` | 132.87 | 136.02 | 133.52 |
| 10 | Linear Regression | `location` replacing `city`/`area`/`governorate` | 139.28 | 142.19 | – |
| 11 | Linear Regression | Exp 10 with mode imputation for `location` | 139.18 | 141.82 | – |
| 12 | Linear Regression | Exp 10 with mode imputation for all categorical features | 139.08 | 141.98 | – |
| 13 | Linear Regression | Exp 9 features + log target + log `area_sqm` | 116.19 | 117.55 | 115.06 |
| 13a | Ridge (GridSearchCV) | Regularisation on Exp 13 | 116.22 | 117.41 | – |
| 13b | Lasso (GridSearchCV) | Regularisation on Exp 13 | 118.40 | 118.76 | – |
| 13c | ElasticNet (GridSearchCV) | Regularisation on Exp 13 | 116.59 | 117.45 | – |
| 14a | Linear Regression | + 10 keyword flags from listing text | 112.21 | 114.74 | 111.64 |
| 14b | Linear Regression | + filled coordinates | 112.21 | 114.74 | – |
| 14c | Linear Regression | `location_full` replacing `city`/`area`/`governorate` | 112.25 | 114.79 | – |
| 14d | Linear Regression | Coordinates replacing location categories | 128.50 | 130.99 | – |
| 15 | Decision Tree | Exp 14c features + coordinates | 134.80 | 138.41 | – |
| 16 | Random Forest | Same features as Exp 15 | **104.27** | **107.45** | **102.26** |

**Final submission:** Experiment 16 (Random Forest), Kaggle MAE **102.26 BHD**, compared with 181.27 BHD for the first submitted baseline.

---

## Phase 1 – Baseline and Workflow (Experiments 1–3)

**Experiment 1 – Baseline.** A Linear Regression model with `property_type` and `area_sqm` was built after data cleaning and before the EDA, to obtain a first reference score. The two features were chosen as the most basic drivers of rent (what kind of property it is and how large it is), and both were almost fully available. Validation MAE: 179.13 BHD (R² 0.4365); Kaggle MAE: 181.27 BHD.

**Experiment 2 – Baseline recreated.** After further cleaning updates, the baseline was recreated to confirm that the changes did not affect performance. The result was almost identical (validation MAE 179.07 BHD; Kaggle 181.15 BHD).

**Experiment 3 – Bedrooms and bathrooms.** Based on the EDA finding that median rent generally increases with room counts, `bedrooms` and `bathrooms` were added. Preprocessing was moved into a `Pipeline` with a `ColumnTransformer`, so that imputation and encoding were learned from the training data only, and five-fold cross-validation was introduced. Validation MAE improved to 162.67 BHD, and the Kaggle score to 163.29 BHD.

## Phase 2 – Transformations and Regularisation on the Small Feature Set (Experiments 4–6)

**Experiment 4 – Transforming area.** As `area_sqm` was strongly right-skewed, Log, Box-Cox and Yeo-Johnson transformations were tested. All three performed worse than Experiment 3 (best: Log, CV MAE 172.43 BHD).

**Experiment 5 – Transforming the target.** As `rent` was strongly right-skewed, target transformations were tested with `TransformedTargetRegressor`. The Log version was worse than Experiment 3 (CV MAE 173.96 BHD), while Box-Cox and Yeo-Johnson produced invalid, extremely large predictions in one fold. The experiment was deferred for further investigation.

**Experiment 6 – Regularisation.** Ridge, Lasso and ElasticNet were compared with Linear Regression on the Experiment 3 features. None improved meaningfully on Linear Regression (best validation MAE 162.62 BHD).

*At this stage, transformations and regularisation did not help, so the focus moved to adding more information through additional features.*

## Phase 3 – Adding EDA-Informed Features (Experiments 7–9)

**Experiment 7.** `city`, `furnished`, `include_w_e` and the three listing indicators with variation (`is_super_agent`, `is_featured`, `is_premium`) were added. Missing categorical values were kept as an explicit `Unknown` category, and missing indicators were not treated as 0, following the EDA finding that their absence is structural. Validation MAE improved substantially to 140.93 BHD (Kaggle 140.62 BHD).

**Experiment 8.** `area` and `governorate` were added as further geographical detail. Validation MAE: 136.53 BHD (Kaggle 137.60 BHD).

**Experiment 9.** `agency` was added, with missing values as `Unknown`. Validation MAE: 132.87 BHD (Kaggle 133.52 BHD).

## Phase 4 – Alternative Location Representation (Experiments 10–12)

**Experiments 10–12.** `city`, `area` and `governorate` were replaced with the single column `location`, first with missing values as `Unknown` (Experiment 10), then with mode imputation for `location` (Experiment 11) and for all categorical features (Experiment 12). All three were clearly worse than Experiment 9 (validation MAE around 139 BHD), and changing the imputation made little difference. `location` is missing for 34% of listings, and mode imputation assigns all of them to a single location (Al Juffair), which may explain why it could not replace the other geographical columns.

## Phase 5 – Transformations Revisited (Experiments 13–13c)

**Experiment 13 – Log target and log area together.** Returning to the Experiment 9 features, the target and `area_sqm` were log-transformed together. Unlike in Experiments 4 and 5, where each transformation was tested separately on four features, this produced the largest single improvement in the project: validation MAE 116.19 BHD and Kaggle 115.06 BHD. One possible explanation is that rent behaves more like a multiplicative relationship (for example, location and property type affecting rent proportionally), which a linear model can represent better on the log scale. Transforming both together may also avoid the extreme predictions seen in Experiment 5.

**Experiments 13a–13c – Regularisation with GridSearchCV.** Ridge, Lasso and ElasticNet were tuned with `GridSearchCV` wrapped around the full model, so that the penalty strength was chosen by MAE in BHD rather than by error on the log scale. None improved meaningfully on Experiment 13, and the searches selected weak penalties. This, together with the small gap between training and validation MAE found later (111.57 vs 112.25 BHD for Experiment 14c), suggests that the Linear Regression models were not overfitting.

## Phase 6 – Feature Engineering after Further EDA (Experiments 14a–14d)

After the initial experiments, two further investigations were added to the EDA notebook: the relationship between the location columns and the coordinates (Section 2.2.2), and the relationship between listing text and rent (Section 3.2.10). Two sets of features were created from these findings: missing coordinates filled from `location_full`, and ten binary keyword flags from the combined `title`, `description` and `amenities` text.

**Experiment 14a – Keyword flags.** Adding the ten flags improved validation MAE from 116.19 to 112.21 BHD, with lower MAE in all five CV folds (Kaggle 111.64 BHD).

**Experiment 14b – Filled coordinates.** Adding the coordinates had no effect (difference below 0.001 BHD). This matched the EDA finding that each location has a single coordinate pair, so the coordinates repeat information already in the location columns.

**Experiment 14c – `location_full`.** Replacing `city`, `area` and `governorate` with `location_full` produced equivalent performance (validation MAE 112.25 BHD) using a single, complete column. This configuration was carried forward.

**Experiment 14d – Coordinates instead of location categories.** Following the instructor's suggestion, the location categories were replaced with the filled coordinates. Performance worsened considerably (validation MAE 128.50 BHD). A possible reason is that Linear Regression gives each coordinate a single coefficient, which may not reflect rent differences that are spread across the map rather than following one direction.

## Phase 7 – Tree-Based Models (Experiments 15–16)

As Linear Regression appeared to have reached a plateau, and the EDA suggested that some relationships differ between groups of listings (for example, between apartments and villas), tree-based models were explored in the order they were introduced in the course. Both used the Experiment 14c features with the filled coordinates added back, and kept the log transformations for comparability.

**Experiment 15 – Decision Tree.** A single tree overfitted heavily: training MAE 13.15 BHD against validation MAE 134.80 BHD, which was worse than Linear Regression.

**Experiment 16 – Random Forest.** Averaging 100 trees reduced the overfitting considerably and gave the best results of the project: validation MAE 104.27 BHD, CV MAE 107.45 BHD, and Kaggle MAE 102.26 BHD. The improvement over Linear Regression was consistent across all five folds. Validation R² was slightly lower than Linear Regression's (0.628 vs 0.644), possibly because the forest predicts some of the most expensive listings less accurately. Training MAE (47.89 BHD) remained well below validation MAE, suggesting room for tuning.

---

## Reflections

- **More informative features mattered more than more complex preprocessing.** The biggest early gains came from adding EDA-informed features (Experiments 7–9), and later from the keyword flags.
- **A technique that fails in one setting may work in another.** The log transformations did not help on four features when tested separately (Experiments 4–5), but gave the largest improvement when applied together to the richer feature set (Experiment 13).
- **Changing one thing at a time made results interpretable.** Keeping the same split, folds and preprocessing meant each difference could be linked to a specific change.
- **Some negative results were informative.** Regularisation, the filled coordinates in Linear Regression and the single Decision Tree did not improve performance, but each helped explain the model's limitations and guided the next step.
- **Validation was a reliable guide to Kaggle performance.** Kaggle scores stayed close to the holdout validation MAE throughout (for example, 112.21 vs 111.64 for Experiment 14a).

## Possible Next Steps

These were not completed before the competition deadline:

- Gradient Boosting, the next method planned in the course order.
- Hyperparameter tuning for the Random Forest (for example, limiting tree depth or leaf size with `RandomizedSearchCV`).
- Testing whether tree-based models can use the coordinates in place of `location_full`.
