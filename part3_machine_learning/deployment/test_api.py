"""
test_api.py - Exercise the deployment mock without starting a server.

Sends sample requests through FastAPI's TestClient, checks the responses,
and saves them to deployment/sample_responses.json as evidence.

Usage (from part3_machine_learning):
    python deployment/test_api.py
"""

import json
import logging
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=".*httpx.*")   # test-client library notice, not our code
from fastapi.testclient import TestClient  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deployment.api import app  # noqa: E402  (loads the model and configures logging)

logger = logging.getLogger(__name__)

SAMPLES = [
    ("Weekday morning peak, clear", {"date_time": "2018-10-02T07:00:00", "weather": "Clear", "temp_c": 8}),
    ("Weekday afternoon peak, rain", {"date_time": "2018-10-02T16:00:00", "weather": "Rain", "temp_c": 10,
                                      "rain_1h": 1.5, "clouds_all": 90}),
    ("Weekend mid-morning, snow", {"date_time": "2018-12-08T10:00:00", "weather": "Snow", "temp_c": -6,
                                   "snow_1h": 0.5, "clouds_all": 90}),
    ("Night, fog", {"date_time": "2018-10-03T03:00:00", "weather": "Fog", "temp_c": 5}),
    ("Invalid weather (should be rejected)", {"date_time": "2018-10-02T07:00:00", "weather": "Hail"}),
]


def main() -> int:
    client = TestClient(app)
    results = {"health": client.get("/health").json(), "predictions": []}
    logger.info("Health check: %s", results["health"])
    failures = 0
    for name, payload in SAMPLES:
        response = client.post("/predict", json=payload)
        body = response.json()
        results["predictions"].append({"case": name, "request": payload,
                                       "status_code": response.status_code, "response": body})
        expected_ok = "Invalid" not in name
        if (response.status_code == 200) != expected_ok:
            failures += 1
            logger.warning("Unexpected status %d for '%s'", response.status_code, name)
        if response.status_code == 200:
            print(f"{name}: {body['predicted_traffic_volume']:,} vehicles ({body['congestion_category']})")
        else:
            logger.info("Request '%s' rejected with status %d: %s", name, response.status_code,
                        body["detail"][0]["msg"] if isinstance(body.get("detail"), list) else body.get("detail"))
            print(f"{name}: rejected with status {response.status_code} as expected")
    out = Path(__file__).resolve().parent / "sample_responses.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Saved %d sample responses to %s (%d unexpected)", len(SAMPLES), out, failures)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
