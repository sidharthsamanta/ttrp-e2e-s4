# Customer-month data dictionary

| Column | Definition | Role |
|---|---|---|
| Customer_ID | Synthetic customer key | Key |
| forecast_month | Month being predicted, YYYY-MM | Key |
| orders_1m | Fulfilled orders in the preceding month | Feature |
| orders_3m | Fulfilled orders in the preceding three months | Feature |
| orders_6m | Fulfilled orders in the preceding six months | Feature |
| units_3m | Item quantities across those three months | Feature |
| value_3m | Quantity times unit price summed over those three months, INR | Feature |
| avg_order_value_3m | Three-month value divided by distinct orders, or zero | Feature |
| active_months_6m | Number of months with a fulfilled order in the preceding six months | Feature |
| days_since_last_order | Days between the last fulfilled order and the forecast month boundary | Feature |
| distinct_products_3m | Unique products in fulfilled orders in the preceding three months | Feature |
| month_of_year | Forecast month number, 01 to 12 | Feature |
| buys_next_month | Whether a fulfilled order occurred in the forecast month | Target |
