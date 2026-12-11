# backend/ (Stage 7): the PropWise AI web API

A **FastAPI** server that loads the trained models from `models/` once at startup and answers
JSON requests from the frontend (Stage 8) or any other client. It never trains anything:
training happens offline in `ml/`, so requests stay fast.

## Run it (Windows Command Prompt, from the project root)

```
.venv\Scripts\activate
python -m ml.build_models
uvicorn backend.app.main:app --reload
```

`ml.build_models` trains the models on your computer (one time, 5-10 min). If you skip it, the API
does it on its first start. It also rebuilds automatically when the installed XGBoost /
scikit-learn / LightGBM versions differ from the ones in `models/versions.json`, because saved
models only load with the versions that wrote them. Set `PROPWISE_AUTO_BUILD=0` to disable this.

Then open **http://127.0.0.1:8000/docs**, pick an endpoint, click **Try it out** → **Execute**.
Press **Ctrl + C** in the terminal to stop the server.

## Endpoints

| Method | Path | What it returns |
|---|---|---|
| GET | `/health` | `{"status": "ok"}` when the models are loaded, otherwise what's missing |
| GET | `/api/v1/meta` | zip codes (with median price), segment names, default sale date |
| POST | `/api/v1/predict` | price, calibrated 90% range, $/sq ft, segment, price zone |
| POST | `/api/v1/explain?top=8` | average-house price + each feature's effect in % (SHAP) |
| POST | `/api/v1/assess` | `{house, asking_price}` → under_priced / fair / over_priced |
| POST | `/api/v1/compare` | `{houses: [{label, house}, ...]}` (2-5) side by side |
| GET | `/api/v1/metrics` | test metrics, CV model comparison, range coverage |
| GET | `/api/v1/map` | segment profiles and price zones for the map |

### A house (request body)

Required: `bedrooms`, `bathrooms`, `sqft_living`, `sqft_lot`, `grade` (1-13), `yr_built`,
`zipcode` (a King County zip such as `"98052"`).
Optional with defaults: `floors` (1), `waterfront` (false), `view` (0), `condition` (3),
`sqft_basement` (0), `yr_renovated` (0 = never).
Optional, filled from the zip code's medians if left out: `lat`, `long`, `sqft_living15`,
`sqft_lot15`. `sale_date` defaults to 2015-05-27 (end of the data).

Invalid input (unknown zip, grade 20, basement bigger than the house...) returns **422** with
a message saying which field is wrong.

## Files

- `app/main.py`     FastAPI app: endpoints, startup model loading (`lifespan`), CORS, timing header
- `app/schemas.py`  Pydantic models: request validation and response shapes (shown in `/docs`)
- `app/service.py`  `PropWiseService`: turns a request into a DataFrame and calls the saved models
- `app/lookups.py`  per-zip defaults computed from the training split
- `tests/test_api.py` 20 tests with FastAPI's `TestClient` (`pytest backend/tests -v`)

Prices are in 2014-15 market terms, the period of the training data; every prediction says so.
