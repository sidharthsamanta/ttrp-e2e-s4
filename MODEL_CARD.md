# Repeat-purchase model card

The model prioritizes synthetic wholesale customers by the chance they place a fulfilled order next month. It supports ranking calls for customers with a fulfilled order in the preceding six months. It does not predict new customers or the effect of a sales call.

Training uses earlier customer-month snapshots. The latest labelled month is sealed until the model choice has been frozen. Validation uses the previous month and compares the model with a baseline using Brier loss, log loss and ROC AUC. The sealed results and row count are in reports/test_result.json.

Forecast snapshots contain only order history available before the forecast date. Model estimates trained on synthetic data should not be treated as real customer recommendations or causal evidence. Scores may drift when order patterns or coverage change.

Run `make raw data split baseline train score` before `make serve`. Confirm `GET /health` and compare `POST /score` against reports/scores.csv. GitHub Actions runs the tests and exercises the deployed interface on the submitted commit.
