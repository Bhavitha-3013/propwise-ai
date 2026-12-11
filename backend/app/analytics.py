"""Read-only analytics for the Market Map and Model Performance pages.

Everything here is computed from files the ML pipeline already saved, so the
numbers are the real evaluation results, not samples or placeholders:

* ``evaluation()`` reads ``reports/test_predictions.csv``: the stacking
  ensemble's predictions for the 4,324 held-out test sales it never saw while
  training, next to their real sale prices.
* ``zone_details()`` assigns every training sale to its K-Means price zone and
  summarises each zone (price spread, typical house, segment mix) plus a map
  outline (the convex hull of the zone's sales).

Both are computed once, on first use, and kept in memory (a few hundred KB).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

RESIDUAL_PCT_EDGES = list(range(-50, 55, 5))            # -50% ... +50% in 5-point steps
SCATTER_POINTS = 1500                                    # points sent for the scatter plot


def _metrics(y: np.ndarray, p: np.ndarray) -> dict:
    err = p - y
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    ape = np.abs(err) / y
    return {
        "R2": round(1 - ss_res / ss_tot, 4),
        "MAE": round(float(np.mean(np.abs(err))), 0),
        "RMSE": round(float(np.sqrt(np.mean(err ** 2))), 0),
        "MAPE": round(100 * float(np.mean(ape)), 2),
        "MedAE": round(float(np.median(np.abs(err))), 0),
        "within_10_pct": round(100 * float(np.mean(ape <= 0.10)), 1),
        "within_20_pct": round(100 * float(np.mean(ape <= 0.20)), 1),
    }


def evaluation(reports_dir) -> dict:
    df = pd.read_csv(reports_dir / "test_predictions.csv")
    y, p = df["price"].to_numpy(float), df["predicted"].to_numpy(float)
    res = p - y
    res_pct = 100 * res / y

    # Residual histogram in % of the real price (fixed bins, plus the two open-ended tails)
    edges = RESIDUAL_PCT_EDGES
    counts, _ = np.histogram(np.clip(res_pct, edges[0], edges[-1]), bins=edges)
    hist_pct = [{"from": a, "to": b, "count": int(c)} for a, b, c in zip(edges[:-1], edges[1:], counts)]
    hist_pct[0]["open_low"] = True       # the first bin also holds everything below -50%
    hist_pct[-1]["open_high"] = True     # the last bin also holds everything above +50%

    # Residual histogram in dollars: 25K bins between -250K and +250K
    d_edges = list(range(-250_000, 275_000, 25_000))
    d_counts, _ = np.histogram(np.clip(res, d_edges[0], d_edges[-1]), bins=d_edges)
    hist_usd = [{"from": a, "to": b, "count": int(c)} for a, b, c in zip(d_edges[:-1], d_edges[1:], d_counts)]

    # Accuracy by price band (quintiles of the real price)
    bands = pd.qcut(df["price"], 5)
    by_band = []
    for interval, g in df.groupby(bands, observed=True):
        gy, gp = g["price"].to_numpy(float), g["predicted"].to_numpy(float)
        by_band.append({"low": float(g["price"].min()), "high": float(g["price"].max()), "houses": len(g),
                        "MAPE": round(100 * float(np.mean(np.abs(gp - gy) / gy)), 2),
                        "MAE": round(float(np.mean(np.abs(gp - gy))), 0),
                        "bias_pct": round(100 * float(np.mean((gp - gy) / gy)), 2)})

    # Scatter: a fixed random sample (same every time) so the chart stays fast
    rng = np.random.default_rng(42)
    idx = rng.choice(len(df), size=min(SCATTER_POINTS, len(df)), replace=False)
    scatter = [{"actual": round(float(y[i]), -2), "predicted": round(float(p[i]), -2),
                "error_pct": round(float(res_pct[i]), 1)} for i in sorted(idx)]

    return {
        "source": "Held-out test set (sales the model never saw during training)",
        "n": int(len(df)),
        "metrics": _metrics(y, p),
        "residual_mean": round(float(res.mean()), 0),
        "residual_median_pct": round(float(np.median(res_pct)), 2),
        "residual_hist_pct": hist_pct,
        "residual_hist_usd": hist_usd,
        "residual_tails_usd": {"below": int(np.sum(res < d_edges[0])), "above": int(np.sum(res > d_edges[-1]))},
        "by_price_band": by_band,
        "scatter": scatter,
        "scatter_n": len(scatter),
        "price_max": float(max(y.max(), p.max())),
    }


def _hull(lat: np.ndarray, lon: np.ndarray, clat: float, clon: float) -> list[list[float]]:
    """Outline of a zone: convex hull of its sales, ignoring the 3% furthest from the centre."""
    d = np.hypot(lat - clat, (lon - clon) * np.cos(np.radians(clat)))
    keep = d <= np.quantile(d, 0.97)
    pts = np.column_stack([lat[keep], lon[keep]])
    if len(pts) < 3:
        return []
    hull = ConvexHull(pts)
    return [[round(float(a), 4), round(float(b), 4)] for a, b in pts[hull.vertices]]


def zone_details(train: pd.DataFrame, zones, segments: np.ndarray) -> dict:
    zt = zones.zones_
    z = zones.predict(train["lat"], train["long"])
    df = train.assign(zone=z, segment=segments, ppsf=train["price"] / train["sqft_living"])
    county_ppsf = float(df["ppsf"].median())
    out = []
    for zid, g in df.groupby("zone"):
        row = zt.loc[int(zid)]
        mix = (g["segment"].value_counts(normalize=True) * 100).round(1)
        out.append({
            "zone": int(zid),
            "price_p25": float(g["price"].quantile(0.25)),
            "price_p75": float(g["price"].quantile(0.75)),
            "median_sqft": float(g["sqft_living"].median()),
            "median_grade": float(g["grade"].median()),
            "median_year_built": int(g["yr_built"].median()),
            "waterfront_pct": round(100 * float(g["waterfront"].mean()), 1),
            "ppsf_vs_county_pct": round(100 * (float(row.median_ppsf) / county_ppsf - 1), 1),
            "top_zipcodes": g["zipcode"].value_counts().head(3).index.astype(str).tolist(),
            "segment_mix": [{"segment": k, "share_pct": float(v)} for k, v in mix.items()],
            "outline": _hull(g["lat"].to_numpy(float), g["long"].to_numpy(float), float(row.lat), float(row.long)),
        })
    return {"county_median_ppsf": round(county_ppsf, 1), "county_median_price": float(df["price"].median()),
            "zones": out}
