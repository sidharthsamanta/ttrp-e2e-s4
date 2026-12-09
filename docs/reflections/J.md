I compute permutation importance on validation only and compare the two estimators using Brier loss, log loss and ROC AUC. The saved choice and fallback use the same predict_proba interface.

The permutation calculation and explanations are implemented in src/boost.py and included in reports/boost.md. src/model_inputs.py owns the feature schema and uses feature_names_in_ from a fitted model, when available. The scikit-learn-compatible constant classifier uses the same prediction interface, tested in tests/test_model_inputs.py.
