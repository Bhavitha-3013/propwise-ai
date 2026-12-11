# PropWise AI: Smart Property Valuation & Price Prediction

**A full-stack machine-learning web app that estimates house prices, gives a calibrated 90% price range, and explains every estimate with SHAP.**

[![Live demo](https://img.shields.io/badge/Live%20demo-propwise--ai--sage.vercel.app-2563eb?style=for-the-badge)](https://propwise-ai-sage.vercel.app)

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-9ACD32)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4-EB5B26)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)

> **Live demo:** https://propwise-ai-sage.vercel.app
>
> The backend runs on a free server that sleeps when idle, so the **first load can take about a minute**
> while it wakes up. The page shows "Waking up the server…" and loads by itself once it is ready.

![PropWise AI home page](docs/screenshots/home.png)

## Results at a glance

Trained on 17,289 real house sales from King County, Washington (Seattle area) and evaluated **once** on
**4,324 held-out sales** the model never saw:

| R² | MAE | RMSE | MAPE | Within ±10% | Within ±20% | 90% range coverage |
|---|---|---|---|---|---|---|
| **0.926** | **$58,526** | $101,461 | **10.97%** | 61.6% of homes | 86.1% of homes | **90.8%** (target 90%) |

Source: [`models/model_card.json`](models/model_card.json) and [`reports/interval_results.json`](reports/interval_results.json).

## Features

- **Price estimate with a 90% range.** Enter the details a buyer knows (7 required fields); the app returns
  a price, a calibrated range, price per sq ft, market segment and price zone.
- **"Why this price?"** Exact SHAP contributions show which features push the price up or down.
- **Asking-price check.** Tells you whether a listing looks under-priced, fair or over-priced, based on the 90% range.
- **Compare up to 5 homes** side by side, with each home's main price drivers and a highlighted best value.
- **Market map.** 30 location-based price zones and 5 market segments on an interactive Leaflet map.
- **Model performance page.** Test metrics, actual-vs-predicted plot, residuals, accuracy by price band and model comparison.

## Screenshots

| Estimate with SHAP explanation | Compare properties |
|---|---|
| ![Estimate page](docs/screenshots/estimate.png) | ![Compare page](docs/screenshots/compare.png) |

| Market map | Model performance |
|---|---|
| ![Market map page](docs/screenshots/map.png) | ![Model performance page](docs/screenshots/model-performance.png) |

## Tech stack

| Layer | Tools |
|---|---|
| Machine learning | Python, pandas, NumPy, scikit-learn, LightGBM, XGBoost, Optuna, SHAP (TreeSHAP), MLflow |
| Backend API | FastAPI, Pydantic v2, Uvicorn |
| Frontend | React 19, Vite, Recharts, Leaflet / react-leaflet |
| Testing | pytest + FastAPI TestClient, Vitest + Testing Library |
| Deployment | Vercel (frontend), Render (backend) |

## ML approach

1. **Data:** [King County House Sales](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction), 21,613 sales from May 2014 to May 2015 ([details](data/README.md)).
2. **Leakage-safe split:** train/test split and cross-validation folds are **grouped by house id**, because 176 houses were sold twice.
3. **Feature engineering in one scikit-learn pipeline:** 17 engineered features (age, distance to downtown, log sizes…),
   out-of-fold target encoding for zip codes, and a log-price target. The API uses the same pipeline, so there is no training/serving skew.
4. **Models:** baselines (Linear, Ridge, Lasso, Decision Tree, Random Forest), then LightGBM and XGBoost tuned with Optuna.
5. **Final model:** a grouped **stacking ensemble** (LightGBM 59%, XGBoost 33%, Ridge 8%), chosen by lowest 5-fold CV MAPE.
6. **Uncertainty:** quantile LightGBM + conformal calibration (CQR) raised test coverage of the 90% range from 78.0% to **90.8%**.
7. **Explainability:** exact SHAP values for the whole ensemble (TreeSHAP for the boosted trees, linear SHAP for Ridge, combined by the stack weights).
8. **Segmentation:** K-Means market segments (k = 5) on house features and 30 geospatial price zones.

| Model (5-fold grouped CV) | MAPE | MAE | R² |
|---|---|---|---|
| Ridge | 13.36% | $72,269 | 0.880 |
| Random Forest | 12.16% | $67,316 | 0.865 |
| LightGBM (Optuna-tuned) | 11.12% | $59,047 | 0.907 |
| XGBoost (Optuna-tuned) | 11.24% | $59,766 | 0.903 |
| **Stacking ensemble** | **11.11%** | **$58,897** | **0.909** |

Source: [`reports/advanced_results.csv`](reports/advanced_results.csv).

## Architecture

```
 React + Vite (Vercel)                 FastAPI (Render)                     Trained models
┌───────────────────────┐   HTTPS   ┌──────────────────────────┐  load   ┌─────────────────────────┐
│ Home · Estimate        │ ───────▶ │ /api/v1/predict           │ ◀────── │ propwise_model.joblib   │
│ Compare · Market Map   │   JSON   │ /api/v1/explain  (SHAP)   │  once   │ interval_model.joblib   │
│ Model Performance      │ ◀─────── │ /api/v1/assess · compare  │         │ segmentation.joblib     │
└───────────────────────┘           │ /api/v1/metrics · map     │         └─────────────────────────┘
                                    └──────────────────────────┘                    ▲
                                                                         trained offline by ml/
```

Training happens offline in the `ml/` package. The API loads the saved models once at startup and validates
every request with Pydantic (bad input gets a clear 422 error). The frontend only calls the API and draws the results.

## Run it locally

Needs Python 3.11+ and Node.js 22+.

```bash
# 1. Backend
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m ml.build_models          # trains the models on your machine (5-10 min, once)
uvicorn backend.app.main:app --reload    # API docs at http://127.0.0.1:8000/docs

# 2. Frontend (in a second terminal)
cd frontend
npm install
npm run dev                        # open http://localhost:5173

# Tests
pytest                             # ML + API tests
cd frontend && npm test            # frontend tests
```

A detailed beginner-friendly setup guide (Windows steps, troubleshooting, notebooks) and the full
stage-by-stage write-up are in [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md).

## Project structure

```
propwise-ai/
├── ml/            data loading, features, training, tuning, stacking, SHAP, price ranges, segmentation
├── backend/       FastAPI app (endpoints, Pydantic schemas, model service) + API tests
├── frontend/      React app (pages, components, API client) + tests
├── notebooks/     01_eda → 06_segmentation_map: the analysis behind each stage
├── models/        trained models + model_card.json (metrics, settings, library versions)
├── reports/       results CSV/JSON, EDA summary, figures, interactive map
├── data/          raw King County dataset
├── tests/         pytest tests for the ml package
├── docs/          screenshots and the developer guide
└── render.yaml    backend deployment config for Render
```

## Limitations

- Prices reflect the **2014-2015** King County market (the period of the training data); today's prices are higher.
  Retraining on newer sales would update the model.
- The model is least accurate for rural and lower-priced areas and for waterfront homes.

## Author

**Bhavitha** · [GitHub](https://github.com/Bhavitha-3013)
