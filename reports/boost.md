# Validation comparison

Previous model: {'brier': np.float64(0.19711485872528056), 'log_loss': 0.5785696198321563, 'roc_auc': np.float64(0.7255174544331171)}. Boosting: {'brier': np.float64(0.20553748558208856), 'log_loss': 0.607787705619552, 'roc_auc': np.float64(0.7267917825146741)}. We use the previous model based on the lower validation Brier score.

## Validation permutation importance
- orders_6m: 0.028148, representing half-year orders.
- orders_1m: 0.028120, representing recent orders.
- days_since_last_order: 0.014701, representing recency.
- units_3m: 0.014404, representing recent volume.
- value_3m: 0.010415, representing recent spending.
