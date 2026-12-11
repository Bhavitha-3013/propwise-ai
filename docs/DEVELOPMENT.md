# PropWise AI: developer guide (setup, stages and details)

> The short project overview is in the main [README](../README.md). This page keeps the full step-by-step setup and the stage-by-stage write-up.

PropWise AI estimates the sale price of a house in King County, Washington (the Seattle area),
gives a price **range** instead of a single number, explains **why** it chose that price, and tells
you whether an asking price looks under-priced, fair or over-priced.

> **Status: Stage 8 of 9 complete** (EDA, features, baselines, advanced models, explainability + price ranges,
> market segmentation + map, FastAPI backend, React dashboard).
> Final model: stacking ensemble, **10.97% MAPE and R² 0.926 on the held-out test set**, with calibrated
> 90% price ranges (**90.8% test coverage**) and exact SHAP explanations.

## Dataset

**House Sales in King County, USA**: 21,613 real sales between May 2014 and May 2015, with 21
columns including size, build grade, condition, waterfront, and exact latitude/longitude.
Source: Kaggle `harlfoxem/housesalesprediction` (also on OpenML as dataset 42092). Details and
checksum are in [`data/README.md`](../data/README.md).

## Quick start

Run these from the `propwise-ai` folder. Python 3.11 or newer, and Node.js 22 LTS or newer for the website (Stage 8).

**Windows: fresh setup from the zip (Command Prompt)**

1. Unzip `propwise-ai-stage8.zip` to a short path, for example `C:\Projects`, so you get
   `C:\Projects\propwise-ai`. (Right-click the zip → *Extract All…*.)
2. Open **Command Prompt** (Start menu → type `cmd` → Enter) and run these commands one at a time:

```
cd C:\Projects\propwise-ai
python --version
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ml.data_loader
python -m ml.build_models
pytest
uvicorn backend.app.main:app --reload
```

| Command | Stage | What it does | Time |
|---|---|---|---|
| `cd C:\Projects\propwise-ai` | | go into the project folder (use your own path) | |
| `python --version` | | check Python is installed: needs **3.11 or newer** | |
| `python -m venv .venv` | | create an isolated environment for this project (once) | 10 s |
| `.venv\Scripts\activate` | | switch into it; the prompt starts with `(.venv)`. **Repeat in every new terminal** | |
| `python -m pip install --upgrade pip` | | update the installer (avoids install errors) | 10 s |
| `pip install -r requirements.txt` | | install all libraries. Re-run when a new stage adds some | 2-5 min |
| `python -m ml.data_loader` | 1 | check the dataset loads | 5 s |
| `python -m ml.build_models` | 2-6 | **train all the models on your computer** (one time): data split, price model, price ranges, segments + map | 5-10 min |
| `pytest` | all | run the tests (**59 should pass**) | ~30 s |
| `uvicorn backend.app.main:app --reload` | 7 | start the web API, then open http://127.0.0.1:8000/docs (see below) | 5 s |
| `jupyter lab` | | open the notebooks in your browser (in a second terminal) | |

**Why you train the models yourself:** saved models (`.joblib` files) only load with the exact
library versions that saved them. XGBoost refuses a file from another version with
`XGBoostError: input stream corrupted`. So the zip ships the code, the data, the tuned settings
(`models/best_params.json`) and the results, but not the model files. `ml.build_models` trains them
on your computer with your versions (Optuna tuning is not repeated) and writes
`models/versions.json`. The API checks that file when it starts: if you later upgrade a library,
it retrains automatically (one time) instead of crashing. `python -m ml.build_models --check`
tells you whether the models match your libraries.

`ml.build_models` runs the stage scripts in order: `ml.make_dataset`, `ml.train_advanced`,
`ml.intervals`, `ml.segmentation`. You can also run them one by one. `python -m ml.train_baselines`
(Stage 3, ~1 min) is optional: its results are already in `reports/`. The notebooks already contain
their outputs, so you can read them before building anything.

**If something goes wrong**
- `'python' is not recognized`: install Python from python.org and tick **"Add python.exe to PATH"**
  in the installer, then open a new Command Prompt.
- In **PowerShell**, if activation says running scripts is disabled, run
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then try again (or use Command Prompt).
- `XGBoostError: input stream corrupted` or another error while loading a `.joblib` file: the model
  files came from a different computer or library version. Run `python -m ml.build_models --force`.
- `ModuleNotFoundError`: the environment isn't active (no `(.venv)` at the start of the prompt), or
  `pip install -r requirements.txt` wasn't re-run after a new stage.
- Run every command from the `propwise-ai` folder (the one containing `README.md`).

**Optional extras**
- Re-run the Optuna tuning yourself (15-25 min): `python -m ml.tune`, or quicker:
  `python -m ml.tune --model lightgbm --trials 10`. Then run `python -m ml.build_models --force`.
- MLflow dashboard (after `train_advanced`): `mlflow ui --backend-store-uri sqlite:///mlflow.db`,
  then open http://127.0.0.1:5000 and click the **propwise-ai** experiment. Press Ctrl + C to stop.
- Interactive map: double-click `reports\propwise_map.html` in File Explorer (needs internet for
  the background map).

### Trying the API in your browser (Windows)

1. In Command Prompt, in the `propwise-ai` folder, with `(.venv)` showing:
   `uvicorn backend.app.main:app --reload`
2. Wait for `Models loaded in ...s` and `Application startup complete.` Leave this window open:
   it **is** the server. (`--reload` restarts it automatically when you edit the code.)
3. Open **http://127.0.0.1:8000/docs** in Chrome or Edge. This page is generated by FastAPI and
   lists every endpoint.
4. Click **POST /api/v1/predict** → **Try it out**. An example house is already filled in
   (Redmond 98052, 3 bedrooms, 2,000 sq ft, grade 8, built 1995). Click **Execute**.
   Scroll down to **Response body** to see the price, the 90% range, the segment and the zone.
5. Change a value (for example `"zipcode": "98042"` or `"sqft_living": 3000`) and Execute again.
   Try a wrong value such as `"grade": 20` to see the **422** validation error.
6. Try **/api/v1/explain** (why this price), **/api/v1/assess** (is an asking price fair?),
   **/api/v1/compare** (2-5 houses), and the GET endpoints **/health** and **/api/v1/metrics**.
   GET endpoints also work by typing the address directly, e.g. http://127.0.0.1:8000/health
7. To stop the server: click the Command Prompt window and press **Ctrl + C**.

To use the command line while the server runs, open a **second** Command Prompt, `cd` into the
folder and run `.venv\Scripts\activate` again. Example request from that second window:

```
curl -X POST http://127.0.0.1:8000/api/v1/predict -H "Content-Type: application/json" -d "{\"bedrooms\":3,\"bathrooms\":2.5,\"sqft_living\":2000,\"sqft_lot\":6000,\"grade\":8,\"yr_built\":1995,\"zipcode\":\"98052\"}"
```

The first start trains the models if they are missing or don't match your library versions
(5-10 minutes, progress shows in the window), so running `python -m ml.build_models` first makes
startup instant. If `/health` says `"status": "error"`, its `detail` says what's wrong; usually
`python -m ml.build_models --force` fixes it. If port 8000 is busy, add `--port 8001` and use
that port in the address.

### Opening the website (Windows)

The dashboard is a React app in `frontend/`. Install **Node.js 22 LTS** once from
https://nodejs.org (default options), then open a new Command Prompt and check `node --version`.

1. **Window 1, the API** (leave it running):
   ```
   cd C:\Projects\propwise-ai
   .venv\Scripts\activate
   uvicorn backend.app.main:app --reload
   ```
2. **Window 2, the website** (a second Command Prompt):
   ```
   cd C:\Projects\propwise-ai\frontend
   npm install
   npm run dev
   ```
   `npm install` is only needed the first time (1-2 min). When you see `Local: http://localhost:5173/`,
   open **http://localhost:5173** in Chrome or Edge.
3. The top right should say **API connected** (green dot). Press **Estimate price** to price the
   example house, type an asking price and press **Check**, then **Add to comparison**. Change the
   zip code, estimate again and add it too, then open the **Compare** tab. Also try **Market map**
   and **Model performance**.
4. To stop: **Ctrl + C** in both windows.

If the page says **API not reachable**, window 1 isn't running (or is still training the models
on its first start). `npm test` (inside `frontend`) runs the 10 website tests.

### Opening a notebook in JupyterLab (Windows)

1. Open a terminal in the `propwise-ai` folder (in File Explorer, click the address bar, type
   `cmd` and press Enter).
2. Activate the environment: `.venv\Scripts\activate`
3. Start JupyterLab: `jupyter lab`. Your browser opens at `http://localhost:8888/lab`.
   Keep the terminal window open while you work; closing it stops Jupyter.
4. In the **file browser on the left**, double-click `notebooks`, then double-click
   `06_segmentation_map.ipynb` (or any earlier notebook, `01` to `05`).
5. Check the kernel name at the top right says **Python 3 (ipykernel)**.
6. Run everything with the menu **Run → Run All Cells**. To run one cell, click it and press
   **Shift + Enter**. A `[*]` next to a cell means it's still running, and it turns into a
   number when done. Notebook 03 takes about 4 minutes. Notebook 04 takes under a minute because
   it only reads the results saved by the build. Notebooks 05 and 06 take about 1-2 minutes each.
   Notebooks 04 to 06 load the trained models, so run `python -m ml.build_models` first.
7. To stop: save (**Ctrl + S**), close the browser tab, then press **Ctrl + C** in the terminal.

The notebooks already contain their outputs, so you can read them without running anything.

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ml.data_loader
python -m ml.build_models
pytest
uvicorn backend.app.main:app --reload
```

Notebooks, in order: `01_eda`, `02_preprocessing_features`, `03_baseline_models`, `04_advanced_models`,
`05_explainability_uncertainty`, `06_segmentation_map`.

## Project structure (and what each part is for)

```
propwise-ai/
├── data/
│   ├── raw/                 original dataset, never edited by hand
│   └── processed/           train.csv / test.csv made by `python -m ml.make_dataset`
├── ml/                      the machine-learning Python package
│   ├── config.py            one place for paths, target column, random seed
│   ├── data_loader.py       downloads, validates and loads the dataset
│   ├── cleaning.py          row-by-row fixes (typos, hidden missing values)
│   ├── split.py             grouped train/test split + grouped CV folds
│   ├── features.py          FeatureEngineer + OutOfFoldTargetEncoder
│   ├── preprocessing.py     linear / tree pipelines, full model pipeline
│   ├── make_dataset.py      builds data/processed/train.csv and test.csv
│   ├── evaluate.py          metrics, grouped cross-validation, error by segment
│   ├── train_baselines.py   Stage 3: cross-validates the 6 baseline models
│   ├── models.py            Stage 4: LightGBM / XGBoost pipelines + Optuna search spaces
│   ├── tune.py              Stage 4: Optuna tuning (grouped CV, pruning)
│   ├── stacking.py          Stage 4: grouped stacking ensemble
│   ├── tracking.py          Stage 4: MLflow logging (optional)
│   ├── train_advanced.py    Stage 4: compare, select, test once, save the final model
│   ├── explain.py           Stage 5: exact SHAP values for the stacking ensemble
│   ├── intervals.py         Stage 5: 90% price ranges (quantile LightGBM + conformal)
│   ├── segmentation.py      Stage 6: K-Means market segments + geospatial price zones
│   ├── mapping.py           Stage 6: interactive folium map
│   ├── build_models.py      trains every model on this computer + version check (python -m ml.build_models)
│   └── viz.py               shared chart style for all notebooks
├── notebooks/
│   ├── 01_eda.ipynb         Stage 1: exploratory data analysis
│   ├── 02_preprocessing_features.ipynb   Stage 2: pipelines, leakage checks
│   ├── 03_baseline_models.ipynb          Stage 3: model comparison, bias-variance, errors
│   ├── 04_advanced_models.ipynb          Stage 4: tuning, stacking, final test, MLflow
│   ├── 05_explainability_uncertainty.ipynb  Stage 5: SHAP, PDP/ICE, price ranges, errors, drift
│   └── 06_segmentation_map.ipynb         Stage 6: segments, price zones, HDBSCAN, map
├── reports/
│   ├── EDA_SUMMARY.md       the key findings in one page
│   ├── baseline_results.csv Stage 3 model comparison (made by ml.train_baselines)
│   ├── propwise_map.html    Stage 6 interactive map (open in a browser)
│   ├── map_data.json        segment + zone data for the web map (Stage 8)
│   └── figures/             every EDA chart as a PNG (for the README / resume)
├── models/
│   ├── propwise_model.joblib  the final trained pipeline (raw house details in, $ out)
│   ├── model_card.json        its scores, settings and library versions
│   ├── interval_model.joblib  the 90% price-range model (Stage 5)
│   ├── segmentation.joblib    segment + zone models (Stage 6)
│   └── best_params.json       Optuna's best settings per model
├── tests/                   automated checks for the ml package (pytest)
├── backend/                 FastAPI web API (Stage 7)
│   ├── app/main.py          endpoints, CORS, startup model loading
│   ├── app/schemas.py       Pydantic request/response models + input validation
│   ├── app/service.py       loads the models once and does predict/explain/assess/compare
│   ├── app/lookups.py       per-zip defaults (location, neighbour sizes) for optional fields
│   └── tests/test_api.py    20 API tests (FastAPI TestClient)
├── frontend/                React dashboard (Stage 8): see frontend/README.md
│   ├── src/pages/           Estimate, Compare, Market map, Model performance
│   ├── src/components/      house form, price-range bar, SHAP chart, asking-price badge
│   └── src/api.js           all calls to the backend
├── requirements.txt         Python libraries the project needs
└── pytest.ini               test settings
```

**Why it's organised this way (beginner notes)**

- **Notebooks are for exploring, `ml/` is for reusable code.** A notebook is great for looking
  at data and explaining what you see. Code that later stages must reuse (loading data,
  building features, training) goes into the `ml/` package, so the API can import the same code
  that training used. That avoids "it worked in my notebook" bugs.
- **`data/raw` is read-only.** All cleaning is done by code, so anyone can rerun it from the
  original file and get the same result (*reproducibility*).
- **`config.py` holds the settings.** Paths, the target column and the random seed are defined
  once. Using one fixed seed (`42`) everywhere makes results repeatable.
- **Tests catch silent breakage.** If the dataset changes or a later edit breaks loading,
  `pytest` fails straight away instead of the model quietly getting worse.
- **ML, backend and frontend are kept separate.** Training happens offline in `ml/`, the
  backend only loads the saved model and serves predictions, and the frontend only draws
  the results. Each part can be changed and tested on its own.

## Stage 1 highlights (EDA)

| | |
|---|---|
| ![price](../reports/figures/01_price_distribution.png) | ![map](../reports/figures/08_price_map.png) |

See [`reports/EDA_SUMMARY.md`](../reports/EDA_SUMMARY.md) for the full list of findings.

## Stage 2 highlights (preprocessing & features)

The whole path from raw house details to a dollar price is **one scikit-learn object**:

```
TransformedTargetRegressor            trains on log(price), returns dollars
└── Pipeline
    ├── FeatureEngineer               17 new features: age, distance to downtown, log sizes...
    ├── ColumnTransformer             impute → scale → splines → out-of-fold zip encoding
    └── model                         (Stage 3+)
```

- **Grouped split by house id**: 176 houses were sold twice. A random split would put 59 of
  them in both train and test; the grouped split puts 0.
- **Leakage-safe target encoding** (`OutOfFoldTargetEncoder`): a pure-noise column with
  3,000 random labels gets a fake 0.41 correlation with price under naive encoding, and 0.00
  under out-of-fold encoding. A unit test checks this.
- **Two pipeline flavours**: *linear* (log sizes, scaling, spline curves, no collinear
  columns) and *tree* (raw values, no scaling).
- **Impact**: the same Ridge model goes from **25.3% to 13.4%** average error (R² 0.70 to 0.88)
  with Stage 2 preprocessing (5-fold grouped CV).

| | |
|---|---|
| ![leakage](../reports/figures/15_target_encoding_leakage.png) | ![impact](../reports/figures/16_preprocessing_impact.png) |

## Stage 3 highlights (baseline models)

5-fold cross-validation grouped by house id, on the training set only (the test set is saved
for Stage 4).

| Model | MAPE | MAE | RMSE | R² |
|---|---|---|---|---|
| Median (dummy) | 42.5% | $220,953 | $376,019 | −0.06 |
| Linear Regression | 13.3% | $71,886 | **$126,211** | **0.881** |
| Ridge | 13.4% | $72,269 | $126,389 | 0.880 |
| Lasso | 13.4% | $72,292 | $126,383 | 0.880 |
| Decision Tree | 16.0% | $88,976 | $167,622 | 0.789 |
| Random Forest | **12.1%** | **$67,145** | $133,307 | 0.866 |

- **Random Forest has the lowest typical error** and beats Ridge on MAPE in all 5 folds.
  **Linear models have the lowest RMSE**, because trees can't extrapolate to the most expensive
  homes (the forest under-predicts the top 1% by about 26%).
- **Bias-variance:** the validation curve puts the best single-tree depth at 10. Learning curves
  show Ridge is limited by bias and the forest by variance, which points to boosting and stacking
  in Stage 4.
- **Negative result:** removing local outliers from training didn't help, so all houses are kept.

| | |
|---|---|
| ![baselines](../reports/figures/17_baseline_comparison.png) | ![bands](../reports/figures/22_error_by_price_band.png) |

## Stage 4 highlights (advanced models)

| Model (5-fold grouped CV) | MAPE | MAE | RMSE | R² |
|---|---|---|---|---|
| Ridge (Stage 3) | 13.36% | $72,269 | $126,389 | 0.880 |
| Random Forest (Stage 3) | 12.16% | $67,316 | $134,124 | 0.865 |
| LightGBM (default) | 11.47% | $61,215 | $115,468 | 0.900 |
| LightGBM (Optuna-tuned) | 11.12% | $59,047 | $111,514 | 0.907 |
| XGBoost (Optuna-tuned) | 11.24% | $59,766 | $113,434 | 0.903 |
| **Stacking ensemble** | **11.11%** | **$58,897** | **$110,307** | **0.909** |

**Final test set (4,324 unseen sales, evaluated once):** MAPE **10.97%**, MAE $58,526,
R² **0.926**. 62% of homes are predicted within ±10% and 86% within ±20%.

- **Optuna**: TPE Bayesian optimisation with a fold-level median pruning rule, 25 trials per model.
- **Grouped stacking**: our own `GroupStackingRegressor` trains the meta-model on out-of-fold
  predictions with folds grouped by house id. Weights: LightGBM 59%, XGBoost 33%, Ridge 8%.
  The Random Forest got 0 weight, so it was left out (model size dropped from 49 MB to 6 MB).
- **Honest note**: the stack beats tuned LightGBM by only 0.01 points of MAPE (not significant,
  p ≈ 0.5). It was chosen by the pre-set "lowest CV MAPE" rule and is slightly better on RMSE.
- **MLflow** logs every CV run and the final test run.

| | |
|---|---|
| ![optuna](../reports/figures/24_optuna_history.png) | ![test](../reports/figures/29_test_set_results.png) |

## Stage 5 highlights (explainability & uncertainty)

- **Exact SHAP for a stacking ensemble.** TreeSHAP for LightGBM/XGBoost (built into both
  libraries) and linear SHAP for Ridge, combined through the stack weights. Contributions add up
  to the prediction to within 1e-5. `StackExplainer.explain_one()` returns the "why this price?"
  breakdown that the API will serve.
- **What drives price:** location (zip code + lat/long/distance, about ±24% on a typical home),
  then living area (±10%) and build grade (±9%).
- **PDP + ICE**, written by hand so related columns stay consistent: 800 → 5,000 sq ft is about
  2× the price; grade 5 → 12 is about 1.7× when everything else is held fixed.
- **Calibrated 90% price ranges.** Quantile LightGBM gives the range's width, centred on the
  ensemble's prediction, then conformal calibration (CQR) widens it. Test coverage went from
  **78.0% (raw) to 90.8%** (target 90%). Median range: about −23% / +26% around the prediction.
- **Error analysis:** the hardest areas are rural zip codes and lower-priced south Seattle /
  Burien neighbourhoods (16-18% error), and waterfront and poor-condition homes.
- **Time-drift backtest:** a model trained only on sales before Feb 2015 under-prices spring 2015
  sales (median −3.8% vs −1.4%), which shows why the model needs regular retraining.

| | |
|---|---|
| ![waterfalls](../reports/figures/32_shap_waterfalls.png) | ![ranges](../reports/figures/35_price_ranges.png) |

## Stage 6 highlights (segmentation & map)

| Segment (K-Means, k = 5) | Share | Median price | $ / sq ft | Model error (MAPE) | 90% range coverage |
|---|---|---|---|---|---|
| Affordable outer suburbs | 28% | $325,000 | $178 | 9.1% | 92.1% |
| Classic city homes | 35% | $427,000 | $293 | 13.5% | 88.9% |
| New urban townhomes | 8% | $433,750 | $292 | 8.4% | 92.5% |
| Rural & acreage | 7% | $550,000 | $221 | 14.1% | 85.7% |
| Upscale suburban | 22% | $760,000 | $256 | 10.0% | 89.5% |

- **k chosen by elbow + silhouette** (best silhouette 0.28 at k = 5). Segments use house features
  only, no price, so a new listing can be segmented before it's priced.
- **30 geospatial price zones** (K-Means on projected km coordinates), compared with **HDBSCAN**
  (28 dense pockets, but 40% of sales labelled as noise).
- **Honest experiment:** adding cluster features to tuned LightGBM didn't help (11.15% vs 11.12%
  CV MAPE), because target-encoded zip codes and coordinates already carry that information.
- **Interactive map:** `reports/propwise_map.html` (folium) with segment, zone and heatmap layers.

| | |
|---|---|
| ![segments](../reports/figures/40_segment_map.png) | ![zones](../reports/figures/41_geo_clusters.png) |

## Stage 7 highlights (FastAPI backend)

| Endpoint | What it does |
|---|---|
| `GET /health` | is the API up and are the models loaded? |
| `POST /api/v1/predict` | price, calibrated 90% range, $/sq ft, market segment, price zone |
| `POST /api/v1/explain` | SHAP breakdown: average-house price, then each feature's effect in % |
| `POST /api/v1/assess` | asking price check: under-priced / fair / over-priced (via the 90% range) |
| `POST /api/v1/compare` | 2-5 houses side by side with each one's top 3 price drivers |
| `GET /api/v1/metrics` | test-set accuracy, model comparison, range coverage |
| `GET /api/v1/meta`, `GET /api/v1/map` | zip codes and segments for the form, map data |

- **Models load once at startup** (FastAPI `lifespan`), so a prediction takes well under 100 ms
  (each response carries an `X-Process-Time-ms` header).
- **Pydantic v2 validation:** realistic ranges for every field, only King County zip codes, and
  cross-field checks (basement smaller than the house, renovation after construction). Bad input
  gets a clear **422** error instead of a nonsense price.
- **Only 7 required fields.** Location, neighbour sizes and sale date are filled from per-zip
  medians of the training data when left out.
- **Same code path as training:** the API calls the saved scikit-learn pipelines, so the features
  are computed exactly as in the notebooks (no training/serving skew).
- **Self-healing startup:** `models/versions.json` records the library versions the models were
  trained with. If they don't match the installed ones (pickles aren't portable across XGBoost or
  scikit-learn versions), the API retrains once before serving instead of crashing.
- **20 API tests** with FastAPI's `TestClient`: sensible prices, SHAP effects multiply back to the
  prediction, all three verdicts, validation errors. CORS is open for the Stage 8 React app (port 5173).

## Stage 8 highlights (React dashboard)

- **React 19 + Vite**, charts with **Recharts**, map with **Leaflet / react-leaflet** (OpenStreetMap).
- **Estimate page:** form with only the details a buyer knows, price + calibrated 90% range bar,
  segment and price zone, an **asking-price badge** (under-priced / fair / over-priced, with icon
  and label, not colour alone), and a **"Why this price?" SHAP chart** (raises vs lowers the price).
- **Compare page:** up to 5 houses (kept after refresh), price bars with 90% range whiskers and each
  house's top 3 price drivers. Good for "what is the same house worth in another zip code?"
- **Market map:** the 30 K-Means price zones coloured by $/sq ft, your last estimate's zone
  highlighted, and the 5 market segments.
- **Model performance page:** test MAPE / MAE / R², model comparison, range coverage before and after
  conformal calibration, stacking weights.
- **Engineering:** one API module with readable 422 messages, a dev proxy (no CORS issues), light
  and dark mode, and **10 frontend tests** (Vitest + Testing Library with a faked API).

| | |
|---|---|
| ![estimate](../reports/figures/42_frontend_estimate.png) | ![model](../reports/figures/43_frontend_model.png) |

## Roadmap

1. ✅ **Setup & EDA**
2. ✅ **Preprocessing & feature engineering** (scikit-learn Pipelines, leakage-safe target encoding, grouped split)
3. ✅ **Baseline models** (Linear, Ridge, Lasso, Decision Tree, Random Forest) with 5-fold grouped cross-validation
4. ✅ **Advanced models** (LightGBM/XGBoost, Optuna tuning, grouped stacking, MLflow tracking, final test)
5. ✅ **Explainability & uncertainty** (SHAP, PDP/ICE, conformal quantile price ranges, error analysis, drift)
6. ✅ **Market segmentation** (K-Means segments, geospatial price zones, HDBSCAN, interactive map)
7. ✅ **Backend** (FastAPI, Pydantic validation, SHAP/assess/compare endpoints, API tests)
8. ✅ **Frontend** (React + Recharts dashboard: estimate, SHAP chart, asking-price badge, compare, map, model page)
9. Deployment (Docker, GitHub Actions CI, hosting)
