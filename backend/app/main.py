"""PropWise AI web API (FastAPI).

Start it from the project root (the folder with README.md):

    uvicorn backend.app.main:app --reload

then open http://127.0.0.1:8000/docs for interactive documentation, where you
can try every endpoint in the browser ("Try it out" → "Execute").

Endpoints (all JSON):

    GET  /health               is the API up and are the models loaded?
    GET  /api/v1/meta          zip codes, segment names, notes (for the frontend form)
    POST /api/v1/predict       price + 90% range + segment + price zone
    POST /api/v1/explain       "why this price?" SHAP breakdown
    POST /api/v1/assess        is an asking price under-priced / fair / over-priced?
    POST /api/v1/compare       compare 2-5 houses side by side
    GET  /api/v1/metrics       model accuracy, model comparison, price-range coverage
    GET  /api/v1/map           segment + zone data for the map
    GET  /api/v1/evaluation    test-set predictions vs real prices (charts on the Model page)

How it works: the models are loaded **once** when the server starts (in
``lifespan``), not on every request, so each prediction takes milliseconds.
If the models are missing, or were saved with different library versions than
the ones installed, they are trained first (one time, about 5-10 minutes).
Set PROPWISE_AUTO_BUILD=0 to turn that off.
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from backend.app.schemas import (AssessRequest, AssessResponse, CompareRequest, CompareResponse,
                                 ExplanationResponse, HouseFeatures, PredictionResponse)
from backend.app.service import ModelsMissing, PropWiseService

log = logging.getLogger("propwise")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.perf_counter()
    try:
        auto_build = os.getenv("PROPWISE_AUTO_BUILD", "1") != "0"
        if auto_build:
            from ml.build_models import build, ensure_models
            ensure_models()          # builds the models if missing or made with other library versions
        try:
            state["service"] = PropWiseService()
        except ModelsMissing as e:
            if not auto_build:
                raise
            log.warning("%s Rebuilding the models once...", e)
            build()
            state["service"] = PropWiseService()
        log.info("Models loaded in %.1fs", time.perf_counter() - t0)
    except Exception as e:              # start anyway, so /health can explain what's wrong
        state["error"] = str(e) if isinstance(e, ModelsMissing) else f"{type(e).__name__}: {e}"
        log.error(state["error"])
    yield
    state.clear()


app = FastAPI(
    title="PropWise AI",
    version="1.0.0",
    description=("Smart property valuation for King County, WA: price estimates with calibrated 90% ranges, "
                 "SHAP explanations, asking-price checks and market segments. "
                 "Prices are in 2014-15 market terms (the period of the training data)."),
    lifespan=lifespan,
)

# Let the React frontend call this API. Locally it runs on port 5173; once deployed,
# put the website address(es) in the ALLOWED_ORIGINS setting, separated by commas,
# e.g. ALLOWED_ORIGINS=https://propwise-ai.vercel.app
LOCAL_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:4173"]
EXTRA_ORIGINS = [o.strip().rstrip("/") for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=LOCAL_ORIGINS + EXTRA_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-ms"] = f"{1000 * (time.perf_counter() - t0):.1f}"
    return response


def service() -> PropWiseService:
    if "service" not in state:
        raise HTTPException(503, detail=state.get("error", "Models are still loading"))
    return state["service"]


@app.get("/health", tags=["system"])
def health():
    if "service" in state:
        card = state["service"].card
        return {"status": "ok", "model": card["model"], "trained_at": card["trained_at"]}
    return {"status": "error", "detail": state.get("error", "not loaded")}


@app.get("/api/v1/meta", tags=["info"])
def meta():
    return service().meta()


@app.post("/api/v1/predict", response_model=PredictionResponse, tags=["valuation"])
def predict(house: HouseFeatures):
    """Estimated sale price, a calibrated 90% price range, the market segment and the price zone."""
    return service().predict([house])[0]


@app.post("/api/v1/explain", response_model=ExplanationResponse, tags=["valuation"])
def explain(house: HouseFeatures, top: int = 8):
    """Why this price? Starts from the average house and lists each feature's effect in %."""
    if not 1 <= top <= 15:
        raise HTTPException(422, detail="top must be between 1 and 15")
    return service().explain(house, top=top)


@app.post("/api/v1/assess", response_model=AssessResponse, tags=["valuation"])
def assess(req: AssessRequest):
    """Compare an asking price with the model's estimate and 90% range."""
    return service().assess(req.house, req.asking_price)


@app.post("/api/v1/compare", response_model=CompareResponse, tags=["valuation"])
def compare(req: CompareRequest):
    """Price 2-5 houses side by side, with each one's top 3 price drivers."""
    return service().compare(req.houses)


@app.get("/api/v1/metrics", tags=["info"])
def metrics():
    """Model accuracy on the held-out test set, the model comparison, and price-range coverage."""
    return service().metrics()


@app.get("/api/v1/map", tags=["info"])
def map_data():
    """Segment profiles and price zones for the frontend map."""
    return service().map_data()


@app.get("/api/v1/evaluation", tags=["info"])
def evaluation():
    """Held-out test set: actual vs predicted sample, residual distribution, error by price band."""
    return service().evaluation()
