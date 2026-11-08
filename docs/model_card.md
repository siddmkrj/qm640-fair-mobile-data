# Model card: poor-speed classifier (LightGBM)

Format follows Mitchell et al. (2019). File: `models/lightgbm_poor_speed.joblib`. Code: `scripts/13_final_classifiers.py`.

## Model details
- Type: gradient-boosted trees (LightGBM 4.7), 15 leaves, minimum 500 tests per leaf, early stopping on 2022 AUC.
- Target: poor = 1 when 4G download speed is below 1.583 Mbps (20th percentile of all de-duplicated 2018 to 2024 4G download tests).
- Features: provider, circle category, circle (one-hot), signal strength (dBm) with a missing flag, log active subscribers of the provider in the circle (load proxy), month (sine and cosine). Numeric features are standardised.
- Compared with: a signal-only rule (current practice proxy), logistic regression (baseline), and an MLP neural network (64 and 32 units).
- Compute: CPU only. Training takes under 10 seconds on a laptop.

## Intended use
- Planning and audit: find circles and providers where poor service is likely, and test whether a quality model treats groups fairly.
- Users: TRAI and DoT analysts, Digital Bharat Nidhi planners, operator network-planning teams, researchers.
- Out of scope: ranking providers, penalising an operator, any decision about a person.

## Data
- Train 2018 to 2021 (146,470 tests, 29.0% poor). Validation 2022 (16,303, 17.6% poor). Test 2023 to 2024 (58,442, 11.3% poor).
- Sample: stratified, up to 15,000 de-duplicated tests per provider and circle category.

## Performance (decision threshold 0.508, chosen for best F1 on 2022)
| Split | AUC | Recall | Precision | F1 | Accuracy |
|---|---|---|---|---|---|
| Train 2018–2021 | 0.648 | 0.449 | 0.404 | 0.425 | 0.647 |
| Validation 2022 | 0.699 | 0.634 | 0.285 | 0.393 | 0.656 |
| Test 2023–2024 | 0.677 | 0.690 | 0.172 | 0.276 | 0.591 |

## Fairness on the 2023 to 2024 test years
- False-negative rate by category: Metro 0.56, B 0.29, C 0.27, A 0.25 (gap 0.31, 95% CI 0.27 to 0.35).
- False-negative rate by provider: Airtel 0.93, Vi 0.49, Jio 0.48, BSNL 0.00 (gap 0.93). The model flags every BSNL test as poor.
- Four-fifths ratio of selection rates: 0.34 by category, 0.04 by provider. Both fail.
- SHAP: provider is the strongest feature (mean absolute SHAP 0.065), then signal (0.038) and circle (0.017).

## Mitigation tested
| Option | AUC | FNR gap category | FNR gap provider |
|---|---|---|---|
| None | 0.677 | 0.31 | 0.93 |
| Reweighing by group and label | 0.585 | 0.09 | 0.24 |
| Subscriber representation weights | 0.629 | 0.36 | 0.35 |
| Category thresholds for equal recall | 0.677 | 0.17 | 0.76 |

## Caveats
- Drift: the share of poor tests fell from 29% to 11%. AUC fell from 0.699 to 0.677 (z = −3.23, p = .001). Probabilities are not calibrated to the 2023 to 2024 rate.
- The model learns a provider shortcut. Do not use its output to compare providers.
- Retrain each year. Track the false-negative rate by group each quarter.
