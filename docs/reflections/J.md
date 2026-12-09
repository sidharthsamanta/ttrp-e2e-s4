I compute permutation importance on validation only and compare the two estimators using Brier loss, log loss and ROC AUC. The saved choice and fallback use the same predict_proba interface.

The permutation calculation and explanations are implemented directly in src/train.py and included in reports/boost.md. config/feature_explanations.json supplies descriptions, and src/model_inputs.py owns the feature schema and uses feature_names_in_ from a fitted model, when available. The scikit-learn-compatible constant classifier uses the same prediction interface, tested in tests/test_model_inputs.py.

make train saves the fitted preprocessing and estimator together at models/model.joblib. make score loads that exact joblib pipeline and calls predict_proba. The serialized pipeline regression test verifies the same path.
