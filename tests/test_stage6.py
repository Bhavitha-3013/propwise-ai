"""Tests for Stage 6: segmentation, geo zones, map."""
import numpy as np
import pytest

from ml import config
from ml.cleaning import clean_raw
from ml.data_loader import load_raw_data
from ml.segmentation import GeoZones, MarketSegmenter, choose_k, segment_profiles, to_km
from ml.split import train_test_split_grouped


@pytest.fixture(scope="module")
def data():
    train, test = train_test_split_grouped(clean_raw(load_raw_data()))
    return train.sample(4000, random_state=0).reset_index(drop=True), test.head(200)


def test_to_km_distances():
    xy = to_km([config.CITY_CENTER_LAT, config.CITY_CENTER_LAT + 0.1], [config.CITY_CENTER_LON] * 2)
    assert np.allclose(xy[0], 0) and abs(xy[1, 1] - 11.06) < 0.1    # 0.1° latitude ~ 11 km


def test_segmenter_names_all_five_and_needs_no_price(data):
    train, test = data
    seg = MarketSegmenter(5).fit(train)
    labels = seg.predict(test.drop(columns=["price"]))
    assert set(seg.segment_names) == {"Rural & acreage", "New urban townhomes", "Upscale suburban",
                                      "Classic city homes", "Affordable outer suburbs"}
    assert set(labels) <= set(seg.segment_names)
    prof = segment_profiles(train, seg.predict(train))
    assert prof.loc["Rural & acreage", "median_lot"] == prof["median_lot"].max()


def test_geo_zones_assign_every_house(data):
    train, test = data
    z = GeoZones(10).fit(train.lat, train.long, train.price, train.sqft_living)
    assert len(z.zones_) == 10 and z.zones_["value_rank"].min() == 1
    assert len(z.predict(test.lat, test.long)) == len(test)


def test_choose_k_returns_scores(data):
    train, _ = data
    Z = np.random.default_rng(0).normal(size=(500, 3))
    out = choose_k(Z, range(2, 5), sample=300)
    assert list(out.index) == [2, 3, 4] and (out.inertia.diff().dropna() < 0).all()


def test_map_builds(tmp_path, data):
    pytest.importorskip("folium")
    from ml.mapping import build_map
    train, _ = data
    seg = MarketSegmenter(5).fit(train)
    z = GeoZones(8).fit(train.lat, train.long, train.price, train.sqft_living)
    path = build_map(train.assign(segment=seg.predict(train)), z.zones_, sample=300, path=tmp_path / "m.html")
    assert path.exists() and "leaflet" in path.read_text().lower()
