"""Interactive map of segments and price zones (Stage 6), built with folium.

folium writes a single HTML file using the Leaflet map library. Open
``reports/propwise_map.html`` in any browser (it needs internet access for
the background map tiles). Use the layer switcher (top right) to turn the
layers on and off:

* **Property segments**: a sample of sales, coloured by K-Means segment.
* **Price zones**: one circle per geospatial zone, coloured by median price
  per sq ft (darker = more expensive), sized by number of sales.
* **Price heatmap**: where the most expensive sales per sq ft concentrate.
"""
from __future__ import annotations

import pandas as pd

from ml import config

MAP_FILE = config.PROJECT_ROOT / "reports" / "propwise_map.html"

SEGMENT_COLORS = {                      # fixed order, never cycled
    "Affordable outer suburbs": "#257de0",
    "Classic city homes": "#f47230",
    "New urban townhomes": "#00b894",
    "Rural & acreage": "#f2a600",
    "Upscale suburban": "#6a4ce2",
}
BLUES = ["#deebf7", "#9ecae1", "#6baed6", "#3182bd", "#08519c", "#08306b"]


def _blue(v, lo, hi):
    i = int((v - lo) / (hi - lo + 1e-9) * (len(BLUES) - 1))
    return BLUES[max(0, min(len(BLUES) - 1, i))]


def build_map(houses: pd.DataFrame, zones: pd.DataFrame, sample: int = 3000, path=MAP_FILE):
    import folium
    from folium.plugins import HeatMap

    m = folium.Map(location=[config.CITY_CENTER_LAT, -122.2], zoom_start=10, tiles="OpenStreetMap")

    seg_layer = folium.FeatureGroup(name="Property segments (sample of sales)")
    for _, r in houses.sample(min(sample, len(houses)), random_state=config.RANDOM_STATE).iterrows():
        folium.CircleMarker(
            [r.lat, r.long], radius=3, weight=0, fill=True, fill_opacity=0.75,
            fill_color=SEGMENT_COLORS.get(r.segment, "#666666"),
            tooltip=f"{r.segment}: ${r.price:,.0f}, {r.sqft_living:,} sq ft, grade {r.grade}",
        ).add_to(seg_layer)
    seg_layer.add_to(m)

    zone_layer = folium.FeatureGroup(name="Price zones (median $ per sq ft)")
    lo, hi = zones.median_ppsf.min(), zones.median_ppsf.max()
    for zid, z in zones.iterrows():
        folium.CircleMarker(
            [z.lat, z.long], radius=6 + (z.houses ** 0.5) / 3, color="#191919", weight=1,
            fill=True, fill_opacity=0.85, fill_color=_blue(z.median_ppsf, lo, hi),
            tooltip=(f"Zone {zid}: ${z.median_ppsf:,.0f}/sq ft, median ${z.median_price:,.0f}, "
                     f"{int(z.houses):,} sales (rank {int(z.value_rank)} of {len(zones)})"),
        ).add_to(zone_layer)
    zone_layer.add_to(m)

    heat = folium.FeatureGroup(name="Price per sq ft heatmap", show=False)
    h = houses.assign(ppsf=houses.price / houses.sqft_living)
    HeatMap(h[["lat", "long", "ppsf"]].values.tolist(), radius=9, blur=12, min_opacity=0.2).add_to(heat)
    heat.add_to(m)

    folium.Marker([config.CITY_CENTER_LAT, config.CITY_CENTER_LON], tooltip="Downtown Seattle",
                  icon=folium.Icon(color="orange", icon="star")).add_to(m)

    legend = "".join(f'<div><span style="display:inline-block;width:10px;height:10px;border-radius:50%;'
                     f'background:{c};margin-right:6px"></span>{n}</div>' for n, c in SEGMENT_COLORS.items())
    m.get_root().html.add_child(folium.Element(
        f'<div style="position:fixed;bottom:24px;left:24px;z-index:999;background:white;padding:10px 12px;'
        f'border-radius:6px;box-shadow:0 1px 4px rgba(0,0,0,.25);font:13px sans-serif;color:#191919">'
        f'<b>Property segments</b>{legend}</div>'))
    folium.LayerControl(collapsed=False).add_to(m)
    path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(path))
    return path
