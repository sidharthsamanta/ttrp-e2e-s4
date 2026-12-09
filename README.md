# Which customers will order again next month?

A wholesale shop wants to know which past customers will order again next month, so the sales team can call the right people.

<!-- ttrp-story 8c0ab6b96a8a -->

## My story

### Build the repeat-purchase dataset from the order export

The shop's sales team calls past customers every month, but they choose whom to call from memory. I took the raw order export, kept each order's latest status, and built one clean row per customer and month. Every later step works from this one table.

### Split by time and set a baseline

I split the months in time order: older months to learn from, one month to choose with, and the last month sealed for one final test. I set a baseline that gives every customer the same chance. Any model now has to beat it.

### Beat the baseline with logistic regression

I trained a logistic regression, which shows how each feature pushes the chance up or down. I compared it with the baseline on the validation month and wrote down which one to keep and why.

### Score next month's customers with a batch job

I saved the chosen model and wrote a batch job that scores every customer for the coming month. It runs with one command and gives the same file every time. This was my first deployment step: the model now does real work outside a notebook.

### Add features and try gradient boosting

I added new features from the order history and tried gradient boosting. I built the features in one pipeline that is used both for training and for scoring, so the two can never drift apart. I kept the new model only because it did better on the validation month.

### Serve the scores over HTTP

I put the model behind a small web service. It has a health check, answers score requests in JSON, and rejects bad requests with a clear message. Its answers match the batch file exactly.

### Test once and write the model card

At the end, I froze the chosen model and scored it once on the sealed last month. I wrote a model card: what it is for, what data it uses, how well it did, where it can go wrong, and how to run the service.

## What I built

| Backlog | Branch | Commit |
| --- | --- | --- |
| Build the repeat-purchase dataset from the order export | `main` | [c65977c](https://github.com/sidharthsamanta/ttrp-e2e-s4/commit/c65977ce039ba9d847a78bdf4e2fd08d4c89af25) |
| Split by time and set a baseline | `e2e-time-split` | [a40cc6c](https://github.com/sidharthsamanta/ttrp-e2e-s4/commit/a40cc6cd640f9f658d5ea2151f953e5bb381c525) |
| Beat the baseline with logistic regression | `e2e-model-logreg` | [13d3cf6](https://github.com/sidharthsamanta/ttrp-e2e-s4/commit/13d3cf6c934f5e62ff25a1d603d04b3b281dba95) |
| Score next month's customers with a batch job | `e2e-batch-reviewed` | [ede77fc](https://github.com/sidharthsamanta/ttrp-e2e-s4/commit/ede77fc0e96437a607c34bfcae185f5f45a1dc52) |
| Add features and try gradient boosting | `e2e-boosting` | [fae096a](https://github.com/sidharthsamanta/ttrp-e2e-s4/commit/fae096a56be36c01e584233d9ecd08742f4a85ca) |
| Serve the scores over HTTP | `s4-http-service` | [4a7eaaa](https://github.com/sidharthsamanta/ttrp-e2e-s4/commit/4a7eaaad4096527fd71c5561b1c904c0cf0fc5b8) |

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python .ttrp/make_data.py
make data split baseline train score test
make serve                       # then open http://127.0.0.1:8000/health
```

---
Made during a TTRP Tech Residency. My data came from my own seed (9), so my numbers are my own.

