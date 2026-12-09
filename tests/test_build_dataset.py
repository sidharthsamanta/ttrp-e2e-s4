import pandas as pd

from src.build_dataset import COLUMNS, build


def test_features_ignore_forecast_month_and_count_orders_not_lines():
    orders = pd.DataFrame({
        "Order_ID": ["a", "b", "c", "d"], "Customer_ID": ["buyer"] * 4,
        "Order_Date": pd.to_datetime(["2025-03-01", "2025-03-05", "2025-03-07", "2025-04-02"]),
        "Status": ["FULFILLED", "FULFILLED", "CANCELLED", "FULFILLED"],
    })
    items = pd.DataFrame({
        "Order_ID": ["a", "a", "b", "c", "d"], "Product_ID": ["p", "q", "p", "q", "q"],
        "Quantity": [1, 2, 3, 100, 100], "Unit_Price_INR": [10, 20, 30, 100, 100],
    })
    months = pd.PeriodIndex(["2025-04"], freq="M")
    result = build(orders, items, months)
    assert list(result.columns) == COLUMNS
    assert len(result) == 1
    assert result.loc[0, "orders_3m"] == 2
    assert result.loc[0, "units_3m"] == 6
    assert result.loc[0, "value_3m"] == 140
    assert result.loc[0, "buys_next_month"] == 1
    without_target = build(orders.iloc[:-1], items, months)
    pd.testing.assert_frame_equal(result.iloc[:, :-1], without_target.iloc[:, :-1])
    assert without_target.loc[0, "buys_next_month"] == 0


def test_invalid_coverage_exits_without_outputs(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path

    module = Path(__file__).resolve().parents[1] / "src" / "build_dataset.py"
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    for months in [[f"2025-{m:02d}" for m in range(1, 10)],
                   [f"2025-{m:02d}" for m in range(1, 13) if m != 5]]:
        (raw / "coverage.json").write_text(json.dumps({"complete_months": months}))
        result = subprocess.run([sys.executable, str(module)], cwd=tmp_path, capture_output=True, text=True)
        assert result.returncode != 0
        assert "10 consecutive complete months" in result.stderr
        assert not (tmp_path / "data" / "processed").exists()


def test_bad_input_rows_are_rejected_without_rewriting_raw_files(tmp_path):
    import pytest
    from src.build_dataset import read_tables

    customers = tmp_path / "customers.csv"
    orders = tmp_path / "orders.csv"
    items = tmp_path / "order_items.csv"
    customers.write_text("Customer_ID\nbuyer\n")
    valid_order = "a,buyer,2025-03-01,FULFILLED\n"
    header = "Order_ID,Customer_ID,Order_Date,Status\n"
    items.write_text("Order_ID,Product_ID,Quantity,Unit_Price_INR\na,p,1,10\n")
    for body, message in [(valid_order * 2, "orders.csv row 3: duplicate Order_ID"),
                          (valid_order.replace("buyer", "missing"), "orders.csv row 2: unknown Customer_ID")]:
        orders.write_text(header + body)
        with pytest.raises(ValueError, match=message):
            read_tables(tmp_path)
        assert orders.read_text() == header + body
    orders.write_text(header + valid_order)
    source = "Order_ID,Product_ID,Quantity,Unit_Price_INR\na,p,0,10\n"
    items.write_text(source)
    with pytest.raises(ValueError, match="order_items.csv row 2: invalid quantity"):
        read_tables(tmp_path)
    assert items.read_text() == source


def test_event_export_deduplicates_and_uses_indian_order_date(tmp_path):
    import json
    import pytest
    from src.build_dataset import read_events

    export = tmp_path / "export"
    export.mkdir()
    path = export / "order_events.jsonl"
    placed = dict(event_id="a", order_id="order", customer_id="buyer", ts="2025-03-31T20:00:00Z",
                  status="PLACED", lines=[dict(product_id="p", qty=2, unit_price_inr=10)])
    fulfilled = dict(event_id="b", order_id="order", customer_id="buyer", ts="2025-04-01T12:00:00Z", status="FULFILLED")
    returned = dict(fulfilled, event_id="c", ts="2025-04-02T12:00:00Z", status="RETURNED")
    original = "\n".join(map(json.dumps, [placed, placed, fulfilled, returned]))
    path.write_text(original)
    orders, lines = read_events(tmp_path)
    assert len(orders) == len(lines) == 1
    assert orders.iloc[0].Order_Date.strftime("%Y-%m-%d") == "2025-04-01"
    assert orders.iloc[0].Status == "RETURNED"
    path.write_text(original + "\n{}")
    with pytest.raises(ValueError, match="line 5"):
        read_events(tmp_path)
