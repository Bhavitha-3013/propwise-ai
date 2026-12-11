"""API tests (Stage 7). They start the real app with the real models.

Run from the project root:   pytest backend/tests -v
"""
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.schemas import EXAMPLE_HOUSE

HOUSE = dict(EXAMPLE_HOUSE)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:          # "with" runs the lifespan, so models load once
        r = c.get("/health")
        if r.json().get("status") != "ok":
            pytest.skip("Models not trained yet: " + r.json().get("detail", ""))
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_price_range_and_segment(client):
    r = client.post("/api/v1/predict", json=HOUSE)
    assert r.status_code == 200
    body = r.json()
    lo, hi = body["price_range_90"]
    assert 100_000 < body["predicted_price"] < 3_000_000
    assert lo <= body["predicted_price"] <= hi
    assert body["segment"]
    assert 1 <= body["zone"]["value_rank"] <= body["zone"]["n_zones"]
    assert "X-Process-Time-ms" in r.headers


def test_bigger_better_house_costs_more(client):
    small = client.post("/api/v1/predict", json=HOUSE).json()["predicted_price"]
    big = client.post("/api/v1/predict",
                      json={**HOUSE, "sqft_living": 3500, "grade": 10}).json()["predicted_price"]
    assert big > small * 1.2


def test_location_matters(client):
    redmond = client.post("/api/v1/predict", json=HOUSE).json()["predicted_price"]
    kent = client.post("/api/v1/predict", json={**HOUSE, "zipcode": "98042"}).json()["predicted_price"]
    assert redmond > kent


def test_explain_effects_add_up(client):
    r = client.post("/api/v1/explain?top=5", json=HOUSE)
    assert r.status_code == 200
    body = r.json()
    effects = body["effects"]
    # the top 5 features, then one "Other features" line for everything else
    assert len(effects) == 6 and effects[-1]["feature"] == "Other features"
    sizes = [abs(e["effect_pct"]) for e in effects[:-1]]
    assert sizes == sorted(sizes, reverse=True)
    # average-house price x every effect = this house's price (effects multiply, like the log model)
    rebuilt = body["baseline_price"]
    for e in effects:
        rebuilt *= 1 + e["effect_pct"] / 100
    assert abs(rebuilt - body["predicted_price"]) / body["predicted_price"] < 0.01
    # same price as /predict
    pred = client.post("/api/v1/predict", json=HOUSE).json()["predicted_price"]
    assert abs(body["predicted_price"] - pred) / pred < 0.01


def test_explain_top_out_of_range(client):
    assert client.post("/api/v1/explain?top=50", json=HOUSE).status_code == 422


@pytest.mark.parametrize("factor, verdict", [(0.5, "under_priced"), (1.0, "fair"), (2.0, "over_priced")])
def test_assess_verdicts(client, factor, verdict):
    pred = client.post("/api/v1/predict", json=HOUSE).json()["predicted_price"]
    r = client.post("/api/v1/assess", json={"house": HOUSE, "asking_price": pred * factor})
    assert r.status_code == 200
    assert r.json()["verdict"] == verdict


def test_compare(client):
    req = {"houses": [{"label": "Redmond", "house": HOUSE},
                      {"label": "Kent", "house": {**HOUSE, "zipcode": "98042"}}]}
    r = client.post("/api/v1/compare", json=req)
    assert r.status_code == 200
    body = r.json()
    assert len(body["results"]) == 2
    assert body["cheapest"] == "Kent" and body["most_expensive"] == "Redmond"
    assert len(body["results"][0]["top_effects"]) == 3


def test_compare_needs_two_houses(client):
    r = client.post("/api/v1/compare", json={"houses": [{"label": "only one", "house": HOUSE}]})
    assert r.status_code == 422


@pytest.mark.parametrize("bad", [
    {"zipcode": "12345"},                     # not in King County
    {"grade": 20},                            # grade is 1-13
    {"bedrooms": 0},
    {"sqft_basement": 5000},                  # basement bigger than the house
    {"yr_renovated": 1900},                   # renovated before it was built
])
def test_invalid_input_gives_422(client, bad):
    r = client.post("/api/v1/predict", json={**HOUSE, **bad})
    assert r.status_code == 422
    assert r.json()["detail"]                 # a readable error message


def test_missing_required_field(client):
    house = {k: v for k, v in HOUSE.items() if k != "sqft_living"}
    assert client.post("/api/v1/predict", json=house).status_code == 422


def test_metrics(client):
    body = client.get("/api/v1/metrics").json()
    assert 0.85 < body["test_metrics"]["R2"] < 1
    assert body["model_comparison_cv"]


def test_meta_and_map(client):
    meta = client.get("/api/v1/meta").json()
    assert len(meta["zipcodes"]) == 70
    assert len(meta["segments"]) == 5
    assert client.get("/api/v1/map").status_code == 200


def test_version_check_detects_mismatch(monkeypatch):
    """Models saved with other library versions must be flagged (they may not load)."""
    from ml import build_models
    saved = build_models.current_versions()
    monkeypatch.setattr(build_models, "current_versions", lambda: {**saved, "xgboost": "0.0.1"})
    if any("missing" in p for p in build_models.problems()):
        pytest.skip("models not built")
    assert any("xgboost" in p for p in build_models.problems())


def test_evaluation_uses_the_real_test_set(client):
    r = client.get("/api/v1/evaluation")
    assert r.status_code == 200
    body = r.json()
    card = client.get("/api/v1/metrics").json()["test_metrics"]
    assert body["n"] == client.get("/api/v1/metrics").json()["test_rows"]
    assert abs(body["metrics"]["R2"] - card["R2"]) < 1e-3          # same numbers as the model card
    assert abs(body["metrics"]["MAE"] - card["MAE"]) < 1
    assert sum(b["count"] for b in body["residual_hist_pct"]) == body["n"]
    assert 0 < len(body["scatter"]) <= body["n"]
    assert len(body["by_price_band"]) == 5


def test_map_has_zone_details(client):
    body = client.get("/api/v1/map").json()
    details = body["zone_details"]["zones"]
    assert len(details) == len(body["zones"])
    for z in details:
        assert len(z["outline"]) >= 3
        assert abs(sum(s["share_pct"] for s in z["segment_mix"]) - 100) < 1
