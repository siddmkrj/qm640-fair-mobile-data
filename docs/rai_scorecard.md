# Responsible AI scorecard

Criteria: the seven sutras of the India AI Governance Guidelines (Ministry of Electronics and Information Technology, 2025), applied to the MySpeed data and the poor-speed model. Ratings: Met, Partly met, Not met.

| Sutra | Evidence from this study | Rating | Action |
|---|---|---|---|
| Trust is the foundation | Open data, open code, fixed seeds. But 6.9% duplicates, 20% missing circle, a tenfold Haryana surge, and Jio tests at 1.67 times its subscriber share. | Partly met | Publish the datasheet with every release of the data. Re-weight before reporting. |
| People first | The model supports planners. It makes no decision about a person. The dashboard shows a warning on provider comparison. | Met | Keep a human review step before any action. |
| Innovation over restraint | Free tools, CPU only, dashboard and model released for reuse. | Met | Share results with data.gov.in, TRAI and AIKosh. |
| Fairness and equity | LightGBM misses 93% of poor Airtel tests and 0% of BSNL tests. Four-fifths ratio 0.04 by provider. Category C circles are measured at about half the Metro rate. | Not met | Use reweighing or group thresholds. Promote MySpeed in under-measured circles. |
| Accountability | Datasheet, model card, version control, declared conflict of interest. No named owner inside a regulator yet. | Partly met | Name an owner for the model and its quarterly fairness check. |
| Understandable by design | Mixed models give gaps in plain percentages. SHAP shows the provider shortcut. | Met | Show SHAP with each model release. |
| Safety, resilience and sustainability | AUC falls from 0.699 to 0.677 on newer data. Poor share falls from 29% to 11%. Probabilities drift. Low energy use (CPU, seconds to train). | Partly met | Retrain yearly. Monitor drift and calibration each quarter. |

Overall: the data and model are fit for audit and planning, not for ranking providers or allocating funds without re-weighting and human review.
