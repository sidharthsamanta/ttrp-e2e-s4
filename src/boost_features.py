"""Extra features are transformations of the existing historical features."""


def extra(frame):
    result = frame.copy()
    result["order_trend"] = result.orders_1m * 3 - result.orders_3m
    result["recency_per_order"] = result.days_since_last_order / result.orders_6m.clip(lower=1)
    return result
