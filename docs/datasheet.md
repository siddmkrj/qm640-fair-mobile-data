# Datasheet: MySpeed crowdsourced speed tests, April 2018 to December 2024

Format follows Gebru et al. (2021). Prepared for the QM 640 capstone "Fair Mobile Data Service in India".

## Motivation
- Purpose of this copy: to study circle and provider gaps in 4G speed, the bias of crowdsourced data, and the fairness of models trained on it.
- Original publisher: Department of Telecommunications and TRAI, on data.gov.in, under the Government Open Data License – India.

## Composition
- One row is one speed test from the TRAI MySpeed app. Eight fields: operator, technology, download (test type), speed_kbps, signal_strength, lsa (circle), month, year.
- Raw rows: 54,006,839 (April 2018 to March 2025). Study window rows: 53,716,433 (April 2018 to December 2024).
- No person, device, location below circle level, or timestamp is present. No personal data.
- Linked data: TRAI monthly subscription press releases (subscribers and active VLR share per provider and circle), 76 of 81 months parsed.

## Known gaps and biases
| Issue | Size | Effect |
|---|---|---|
| Exact duplicate rows | 3,692,106 (6.9%); 10.4% in 2022, 10.7% in 2023 | Dropped in the final analysis (one copy kept) |
| Circle missing | 20.0% overall; 68% in 2022, 0% in 2024 | Rows kept for completeness analysis only |
| Signal missing | 9.5% | Median-filled with a flag in classifiers |
| Provider over-representation | Jio test share 0.57 vs subscriber share 0.34 (ratio 1.67); Vi 0.56; BSNL 0.29 | Raw medians overstate typical speed by 1 to 3 Mbps |
| Under-measured circles | Category C 3.6 tests per 1,000 active subscribers a year vs Metro 6.8 | Less evidence where service is weakest |
| Haryana surge | 3.0 million tests in 2023 and 1.4 million in 2024 vs about 0.1 to 0.3 million before | Over-weights Haryana in Category B for 2023 to 2024 |
| Speed cap | 233 tests at 149,000 kbps or more | Negligible |
| No 5G label | 5G tests may sit under 4G after 2022 | Some 2023 to 2024 4G speeds may be 5G |

## Collection process
- Volunteers start a test in the app. Who tests is self-selected. Test volume follows app promotion and handset defaults, not a sampling plan.

## Preprocessing in this project
- Provider merge: IDEA, VODAFONE, Vi India to Vi. CELLONE, BSNL to BSNL. DOLPHIN (774) and UNINOR (68) dropped.
- Circle categories: TRAI Metro, A, B, C. Chennai is a Metro circle in MySpeed but part of Tamil Nadu in TRAI tables.
- Scripts: 04 (Parquet), 05 (cleaning, EDA), 06 (TRAI tables), 11 (de-duplication, stratified sample of 221,215 4G download tests).

## Uses
- Suitable: aggregate comparisons by circle, provider and year, with re-weighting to subscriber shares.
- Not suitable: ranking providers from raw test counts or medians, any claim below circle level, any claim about individuals.

## Distribution and maintenance
- Code and derived tables: https://github.com/siddmkrj/qm640-fair-mobile-data. Full raw data is re-downloaded with scripts 01 and 04.
