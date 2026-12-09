"""Serve the exact probabilities produced by the batch output."""
import csv
import json
from functools import lru_cache
from pathlib import Path

from typing import Annotated
from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

app = FastAPI()


class ScoreRequest(BaseModel):
    customers: list[str] = Field(min_length=1, max_length=100)


@lru_cache
def scores():
    with Path("reports/scores.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    return {row["Customer_ID"]: float(row["p_buy"]) for row in rows}


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/model")
def model_record():
    metadata = json.loads(Path("reports/run.json").read_text())
    return {key: metadata[key] for key in ("model_sha256", "data_sha")}


@app.post("/score")
def score(query: ScoreRequest):
    rows = scores()
    for customer in query.customers:
        if customer not in rows:
            return JSONResponse({"error": f"Unknown customer: {customer}"}, status_code=404)
    return {"forecast_month": "2026-01", "scores": [
        {"Customer_ID": customer, "p_buy": rows[customer]} for customer in query.customers]}

@app.get("/top")
def top(n: Annotated[int, Query(ge=1, le=100)]):
    ordered = sorted(scores().items(), key=lambda row: (-row[1], row[0]))[:n]
    return [{"Customer_ID": cid, "p_buy": probability} for cid, probability in ordered]
