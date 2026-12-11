"""Request and response models (Pydantic).

Pydantic checks every incoming request *before* our code runs. If a field
is missing, has the wrong type, or is out of range (e.g. grade 20), FastAPI
automatically answers with HTTP 422 and a message saying which field is wrong.
These classes also generate the interactive docs at /docs.

Only the details a user would know are required. The neighbourhood columns
the model also needs (lat/long, neighbours' sizes) are filled in from the zip
code when they're not given.
"""
from __future__ import annotations

from datetime import date as Date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.app.lookups import KNOWN_ZIPCODES

EXAMPLE_HOUSE = {
    "bedrooms": 3, "bathrooms": 2.25, "sqft_living": 2000, "sqft_lot": 6000, "floors": 2,
    "waterfront": False, "view": 0, "condition": 3, "grade": 8, "sqft_basement": 0,
    "yr_built": 1995, "yr_renovated": 0, "zipcode": "98052",
}


class HouseFeatures(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": EXAMPLE_HOUSE})

    bedrooms: int = Field(..., ge=1, le=15, description="Number of bedrooms")
    bathrooms: float = Field(..., ge=0.5, le=10, description="Bathrooms (0.5 = toilet only, 0.75 = shower, 1 = full)")
    sqft_living: int = Field(..., ge=300, le=15000, description="Interior living area (sq ft)")
    sqft_lot: int = Field(..., ge=500, le=2_000_000, description="Land area (sq ft)")
    floors: float = Field(1, ge=1, le=3.5, description="Number of levels")
    waterfront: bool = Field(False, description="Faces the water?")
    view: int = Field(0, ge=0, le=4, description="Quality of the view, 0 (none) to 4 (excellent)")
    condition: int = Field(3, ge=1, le=5, description="Upkeep, 1 (poor) to 5 (very good)")
    grade: int = Field(..., ge=1, le=13, description="King County build-quality grade, 1-13 (7 = average)")
    sqft_basement: int = Field(0, ge=0, le=5000, description="Part of the living area below ground (sq ft)")
    yr_built: int = Field(..., ge=1900, le=2015, description="Year built")
    yr_renovated: int = Field(0, ge=0, le=2015, description="Year of last renovation, 0 = never")
    zipcode: str = Field(..., description="King County zip code, e.g. 98052")
    # Optional: filled from the zip code when missing
    lat: float | None = Field(None, ge=47.1, le=47.8, description="Latitude (default: zip-code centre)")
    long: float | None = Field(None, ge=-122.6, le=-121.3, description="Longitude (default: zip-code centre)")
    sqft_living15: int | None = Field(None, ge=300, le=10000, description="Avg living area of 15 nearest homes")
    sqft_lot15: int | None = Field(None, ge=500, le=1_000_000, description="Avg lot of 15 nearest homes")
    sale_date: Date | None = Field(None, description="Sale date (default: 2015-05-27, the end of the data)")

    @field_validator("zipcode")
    @classmethod
    def known_zipcode(cls, v: str) -> str:
        v = v.strip()
        if v not in KNOWN_ZIPCODES:
            raise ValueError(f"zip code {v} is not one of the 70 King County zip codes in the data")
        return v

    @model_validator(mode="after")
    def consistent(self):
        if self.sqft_basement >= self.sqft_living:
            raise ValueError("sqft_basement must be smaller than sqft_living")
        if self.yr_renovated and self.yr_renovated < self.yr_built:
            raise ValueError("yr_renovated can't be before yr_built (use 0 for never renovated)")
        return self


class Zone(BaseModel):
    zone_id: int
    median_price_per_sqft: float
    value_rank: int = Field(..., description="1 = most expensive of the 30 zones")
    n_zones: int


class PredictionResponse(BaseModel):
    predicted_price: float
    price_range_90: tuple[float, float] = Field(..., description="90% price range (lower, upper)")
    price_per_sqft: float
    segment: str
    zone: Zone
    note: str


class Effect(BaseModel):
    feature: str
    effect_pct: float = Field(..., description="+12 means this feature raises the price by 12%")


class ExplanationResponse(BaseModel):
    predicted_price: float
    baseline_price: float = Field(..., description="Prediction for an average house")
    effects: list[Effect]


class AssessRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"house": EXAMPLE_HOUSE, "asking_price": 650000}})
    house: HouseFeatures
    asking_price: float = Field(..., gt=10_000, lt=50_000_000)


class AssessResponse(BaseModel):
    verdict: Literal["under_priced", "fair", "over_priced"]
    label: str
    asking_price: float
    predicted_price: float
    price_range_90: tuple[float, float]
    difference_pct: float = Field(..., description="(asking - predicted) / predicted, in %")
    message: str


class CompareItem(BaseModel):
    label: str = Field(..., max_length=60)
    house: HouseFeatures


class CompareRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"houses": [
        {"label": "Redmond 2,000 sq ft", "house": EXAMPLE_HOUSE},
        {"label": "Same house in Kent", "house": {**EXAMPLE_HOUSE, "zipcode": "98042"}},
    ]}})
    houses: list[CompareItem] = Field(..., min_length=2, max_length=5)


class CompareResult(BaseModel):
    label: str
    predicted_price: float
    price_range_90: tuple[float, float]
    price_per_sqft: float
    segment: str
    top_effects: list[Effect]


class CompareResponse(BaseModel):
    results: list[CompareResult]
    cheapest: str
    most_expensive: str
