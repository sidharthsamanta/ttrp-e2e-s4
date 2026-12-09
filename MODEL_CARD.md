# Repeat-purchase model card

Ranks existing synthetic wholesale customers by the probability of placing a fulfilled order in the next month. Use it to prioritise a manual call list. It cannot estimate the effect of calls, predict for new customers without history, or support targeting real customers.

The source is the seeded 2025 order export. Training uses earlier snapshots, validation is the penultimate month, and the final labelled month is sealed until the choice is frozen. Prior orders are limited to data available before the forecast.

| Split | Candidate | Brier | Log loss | ROC AUC |
|---|---|---:|---:|---:|
| Validation | logreg | 0.1925 | 0.5690 | 0.7412 |
| Validation | baseline | 0.2267 | 0.6458 | 0.5000 |
| Sealed 2025-12 | frozen model | 0.1963 | 0.5822 | 0.7210 |
| Sealed 2025-12 | baseline | 0.2254 | 0.6430 | 0.5000 |

Sealed sample size 242. The single synthetic year limits what this tells us about drift and seasonality. Monitor new customer mix and changes in order coverage.

Run `make raw data split baseline train score` and then `make serve`. POST /score takes a JSON object with a `customers` list. It returns customer probabilities from reports/scores.csv. The service tests and GitHub Actions deploy check compare the returned probabilities against that file.

## Sealed-month calibration (2025-12)

The table uses the same frozen prediction run as the holdout results. Empty bands have no observed or predicted mean.

| Probability band | Rows | Mean predicted probability | Observed purchase share |
|---|---:|---:|---:|
| (-0.001, 0.2] | 0 | — | — |
| (0.2, 0.4] | 9 | 0.3759 | 0.1111 |
| (0.4, 0.6] | 87 | 0.5076 | 0.4943 |
| (0.6, 0.8] | 74 | 0.6886 | 0.7432 |
| (0.8, 1.0] | 72 | 0.8816 | 0.8333 |
