"""Build a leakage-safe customer-month table from the synthetic shop export."""
import json
from pathlib import Path

import pandas as pd

RAW = Path("data/raw")
OUTPUT = Path("data/processed")
REPORTS = Path("reports")
COLUMNS = ("Customer_ID forecast_month orders_1m orders_3m orders_6m units_3m "
           "value_3m avg_order_value_3m active_months_6m days_since_last_order "
           "distinct_products_3m month_of_year buys_next_month").split()


def coverage(raw):
    months = pd.PeriodIndex(json.loads((raw / "coverage.json").read_text())["complete_months"], freq="M")
    if len(months) < 10 or not months.equals(pd.period_range(months[0], months[-1], freq="M")):
        raise ValueError("coverage.json must list at least 10 consecutive complete months")
    return months


def require(frame, mask, filename, reason):
    if mask.any():
        raise ValueError(f"{filename} row {mask.to_numpy().nonzero()[0][0] + 2}: {reason}")


def read_tables(raw):
    orders = pd.read_csv(raw / "orders.csv", parse_dates=["Order_Date"])
    customers = pd.read_csv(raw / "customers.csv")
    items = pd.read_csv(raw / "order_items.csv")
    require(orders, orders.Order_ID.duplicated(), "orders.csv", "duplicate Order_ID")
    require(orders, ~orders.Customer_ID.isin(customers.Customer_ID), "orders.csv", "unknown Customer_ID")
    require(items, items.Quantity.le(0) | items.Quantity.isna(), "order_items.csv", "invalid quantity")
    return orders, items


def read_events(raw):
    event_path = raw / "export/order_events.jsonl"
    rows = []
    for number, line in enumerate(event_path.read_text().splitlines(), start=1):
        try:
            event = json.loads(line)
            required = {"event_id", "order_id", "customer_id", "ts", "status"}
            if not isinstance(event, dict) or not required <= event.keys():
                raise ValueError("missing event fields")
            timestamp = pd.Timestamp(event["ts"])
            if timestamp.tzinfo is None or event["status"] not in {"PLACED", "FULFILLED", "CANCELLED", "RETURNED"}:
                raise ValueError("invalid timestamp or status")
            if event["status"] == "PLACED" and (not event.get("lines") or any(
                    line["qty"] <= 0 or line["unit_price_inr"] < 0 for line in event["lines"])):
                raise ValueError("invalid order lines")
            rows.append(event)
        except (ValueError, TypeError, KeyError) as error:
            raise ValueError(f"{event_path.name} line {number}: {error}") from error
    events = pd.DataFrame(rows).drop_duplicates("event_id").sort_values(["ts", "event_id"])
    latest = events.drop_duplicates("order_id", keep="last").set_index("order_id")
    placed = events[events.status.eq("PLACED")]
    orders = pd.DataFrame(dict(
        Order_ID=placed.order_id, Customer_ID=placed.customer_id,
        Order_Date=pd.to_datetime(placed.ts, utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize(),
        Status=placed.order_id.map(latest.status)))
    items = pd.DataFrame.from_records(
        (order.order_id, line["product_id"], line["qty"], line["unit_price_inr"])
        for order in placed.itertuples() for line in order.lines)
    items.columns = ["Order_ID", "Product_ID", "Quantity", "Unit_Price_INR"]
    return orders, items


def build(orders, items, months):
    fulfilled = orders[orders.Status.eq("FULFILLED")].assign(period=lambda o: o.Order_Date.dt.to_period("M"))
    fulfilled_items = items.assign(value=lambda i: i.Quantity * i.Unit_Price_INR)
    rows = []
    for month in months:
        history = fulfilled[fulfilled.period.ge(month - 6) & fulfilled.period.lt(month)]
        purchased = set(fulfilled.loc[fulfilled.period.eq(month), "Customer_ID"])
        recent_lines = fulfilled_items.merge(history.loc[history.period.ge(month - 3), ["Order_ID", "Customer_ID"]], on="Order_ID")
        recent = recent_lines.groupby("Customer_ID").agg(units=("Quantity", "sum"), value=("value", "sum"), products=("Product_ID", "nunique"))
        for customer, group in history.groupby("Customer_ID", sort=True):
            n3 = int(group.period.ge(month - 3).sum())
            units, value, products = recent.loc[customer] if customer in recent.index else (0, 0, 0)
            rows.append((customer, str(month), int(group.period.eq(month - 1).sum()), n3, len(group),
                         int(units), float(value), value / n3 if n3 else 0.0, group.period.nunique(),
                         (month.start_time - group.Order_Date.max()).days, int(products), f"{month.month:02d}", int(customer in purchased)))
    return pd.DataFrame(rows, columns=COLUMNS).sort_values(["Customer_ID", "forecast_month"]).reset_index(drop=True)


def main():
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", choices=["tables", "events"], default="tables")
    source = cli.parse_args().source
    months = coverage(RAW / "export" if source == "events" else RAW)
    orders, items = read_events(RAW) if source == "events" else read_tables(RAW)
    table = build(orders, items, months[1:])
    assert not table.duplicated(COLUMNS[:2]).any()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    if source == "events":
        line_stats = items.assign(value=lambda i: i.Quantity * i.Unit_Price_INR).groupby("Order_ID").agg(
            units=("Quantity", "sum"), value=("value", "sum"))
        orders.join(line_stats, on="Order_ID").to_parquet(OUTPUT / "orders.parquet", index=False)
    table.to_parquet(OUTPUT / "customer_month.parquet", index=False)
    (REPORTS / "validation_report.json").write_text(json.dumps({
        "rows": len(table), "months": sorted(table.forecast_month.unique()),
        "checks": {"coverage": True, "unique_keys": True, "binary_target": bool(table.buys_next_month.isin([0, 1]).all())},
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
