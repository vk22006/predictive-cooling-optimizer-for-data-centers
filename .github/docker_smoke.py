# SPDX-License-Identifier: MIT
"""Exercise the production HTTP server without installing test dependencies."""

import csv
import json
from math import isclose
from urllib.request import Request, urlopen

API = "http://127.0.0.1:8000/api"

# The health endpoint also returns HTTP 200 when model loading fails.
with urlopen(f"{API}/health", timeout=10) as response:
    health = json.load(response)
if health["status"] != "healthy" or health["models_loaded"] is not True:
    raise SystemExit(f"Backend is not ready: {health}")

with open("data/sample_test_data.csv", newline="", encoding="utf-8") as sample:
    row = {key: float(value) for key, value in next(csv.DictReader(sample)).items()}

request = Request(
    f"{API}/predict/combined",
    data=json.dumps({"pre_engineered_row": row}).encode(),
    headers={"Content-Type": "application/json"},
)
with urlopen(request, timeout=30) as response:
    prediction = json.load(response)

# Match the sample-row regression expectations in backend/tests/test_predictions.py.
for field, expected in (("predicted_energy_kwh", 128.8334), ("predicted_temp_c", 32.1529)):
    if not isclose(prediction[field], expected, abs_tol=0.01):
        raise SystemExit(f"Unexpected {field}: {prediction[field]} (expected {expected})")
    print(f"{field} = {prediction[field]}")
