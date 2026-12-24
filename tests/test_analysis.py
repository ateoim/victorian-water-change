"""Unit tests for Victorian Water Change Study (waterchange/analysis.py)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from waterchange.analysis import (
    CODE_NODATA,
    CODE_PERSISTENT_DRY,
    CODE_PERSISTENT_WATER,
    CODE_WATER_GAIN,
    PairUsabilityError,
    analyze_pair,
    classify_change,
    measure_one_pixel_misalignment,
)


def _write_synthetic_tif(
    path: Path,
    green: np.ndarray,
    swir: np.ndarray,
    scl: np.ndarray,
    crs: str = "EPSG:32755",
    res: float = 10.0,
) -> Path:
    transform = from_origin(400000.0, 5890000.0, res, res)
    profile = {
        "driver": "GTiff",
        "height": green.shape[0],
        "width": green.shape[1],
        "count": 3,
        "dtype": "float32",
        "crs": crs,
        "transform": transform,
        "nodata": np.nan,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(green.astype(np.float32), 1)
        dst.write(swir.astype(np.float32), 2)
        dst.write(scl.astype(np.float32), 3)
    return path


def test_thousand_changed_10m_pixels_equal_exactly_0_10_km2(tmp_path: Path):
    # 50x50 = 2,500 pixels at 10 m resolution (100 m^2 each).
    # t1 has 0 water; t2 gains exactly 1,000 water pixels (20 rows x 50 cols) -> 0.10 km^2.
    shape = (50, 50)
    g1 = np.full(shape, 0.10, dtype=np.float32)
    s1 = np.full(shape, 0.30, dtype=np.float32)  # MNDWI = -0.50 (dry)
    scl = np.full(shape, 4.0, dtype=np.float32)  # clear vegetation/land

    g2 = g1.copy()
    s2 = s1.copy()
    g2[:20, :] = 0.30
    s2[:20, :] = 0.10  # MNDWI = +0.50 (water) -> 1,000 gained pixels

    t1 = _write_synthetic_tif(tmp_path / "t1.tif", g1, s1, scl, res=10.0)
    t2 = _write_synthetic_tif(tmp_path / "t2.tif", g2, s2, scl, res=10.0)
    rep = analyze_pair(t1, t2, tmp_path / "out")

    assert rep.pixel_area_m2 == pytest.approx(100.0)
    assert rep.water_t1_km2 == pytest.approx(0.0)
    assert rep.water_t2_km2 == pytest.approx(0.10)
    assert rep.water_gain_km2 == pytest.approx(0.10)
    assert rep.net_change_km2 == pytest.approx(0.10)


def test_nodata_and_cloud_mask_stay_distinct_from_dry_land():
    m1 = np.array([[0.5, 0.5], [-0.5, -0.5]], dtype=np.float32)
    m2 = np.array([[0.5, -0.5], [0.5, -0.5]], dtype=np.float32)
    # Mask top-right pixel as invalid (e.g., cloud in t2) -> must be CODE_NODATA, NOT water loss!
    valid = np.array([[True, False], [True, True]], dtype=bool)
    code, summary = classify_change(m1, m2, valid, threshold=0.0, area_m2=400.0)

    assert code[0, 0] == CODE_PERSISTENT_WATER
    assert code[0, 1] == CODE_NODATA
    assert code[1, 0] == CODE_WATER_GAIN
    assert code[1, 1] == CODE_PERSISTENT_DRY
    assert summary.loss_km2 == 0.0
    assert summary.gain_km2 == pytest.approx(0.0004)


def test_rejects_geographic_crs_and_low_valid_coverage(tmp_path: Path):
    shape = (10, 10)
    g = np.full(shape, 0.2, dtype=np.float32)
    s = np.full(shape, 0.1, dtype=np.float32)
    scl = np.full(shape, 6.0, dtype=np.float32)

    t1_geo = _write_synthetic_tif(tmp_path / "g1.tif", g, s, scl, crs="EPSG:4326", res=0.001)
    t2_geo = _write_synthetic_tif(tmp_path / "g2.tif", g, s, scl, crs="EPSG:4326", res=0.001)
    with pytest.raises(PairUsabilityError, match="Projected CRS"):
        analyze_pair(t1_geo, t2_geo, tmp_path / "out_geo")

    # 50% cloud cover (SCL=9) violates 90% minimum usability gate.
    scl_cloudy = scl.copy()
    scl_cloudy[:5, :] = 9.0
    t1_ok = _write_synthetic_tif(tmp_path / "c1.tif", g, s, scl, res=20.0)
    t2_bad = _write_synthetic_tif(tmp_path / "c2.tif", g, s, scl_cloudy, res=20.0)
    with pytest.raises(PairUsabilityError, match="Common valid pixel fraction"):
        analyze_pair(t1_ok, t2_bad, tmp_path / "out_cloud", min_valid_fraction=0.90)


def test_one_pixel_misalignment_creates_false_shoreline_change():
    # A 20x20 square reservoir inside a 40x40 grid at 20 m resolution:
    # Identical aligned masks have 0 change; shifting 1 pixel east flips both vertical shorelines
    # (2 edges x 20 pixels = 40 pixels = 40 * 400 m^2 = 0.016 km^2 false change!).
    water = np.zeros((40, 40), dtype=bool)
    water[10:30, 10:30] = True
    valid = np.ones((40, 40), dtype=bool)

    false_km2 = measure_one_pixel_misalignment(water, valid, area_m2=400.0)
    assert false_km2 == pytest.approx(0.016)


def test_sensitivity_is_monotonic_across_thresholds(tmp_path: Path):
    rng = np.random.default_rng(7)
    g = rng.uniform(0.05, 0.35, size=(30, 30)).astype(np.float32)
    s = rng.uniform(0.05, 0.35, size=(30, 30)).astype(np.float32)
    scl = np.full((30, 30), 6.0, dtype=np.float32)

    t1 = _write_synthetic_tif(tmp_path / "s1.tif", g, s, scl, res=20.0)
    t2 = _write_synthetic_tif(tmp_path / "s2.tif", g, s, scl, res=20.0)
    rep = analyze_pair(t1, t2, tmp_path / "out_sens")
    areas = [row.water_t2_km2 for row in rep.sensitivity]
    assert areas[0] >= areas[1] >= areas[2]


def test_negative_offset_reflectance_does_not_flip_mndwi_sign():
    from waterchange.analysis import compute_mndwi

    # Dark upland vegetation pixel with slightly negative green (-0.01) and positive swir (+0.005):
    # Without [0, 1] clamping, (-0.01 - 0.005) / (-0.005) = +3.0 (false water!).
    # With clamping, (0.0 - 0.005) / (0.005) = -1.0 (dry land!).
    g = np.array([[-0.01]], dtype=np.float32)
    s = np.array([[0.005]], dtype=np.float32)
    mndwi = compute_mndwi(g, s)
    assert mndwi[0, 0] < 0.0


def test_committed_provenance_and_results_are_consistent():
    import json

    from waterchange.analysis import ROOT

    prov = json.loads((ROOT / "data" / "provenance.json").read_text(encoding="utf-8"))
    results = json.loads((ROOT / "outputs" / "results.json").read_text(encoding="utf-8"))

    assert prov["target_crs"] == results["crs"] == "EPSG:32755"
    assert results["pixel_area_m2"] == pytest.approx(400.0)
    assert results["valid_fraction"] >= 0.90
    assert results["net_change_km2"] == pytest.approx(
        results["water_t2_km2"] - results["water_t1_km2"], abs=1e-4
    )
    assert results["control_change_pct"] is not None and results["control_change_pct"] < 1.0
    assert results["misaligned_1px_false_change_km2"] > 0.0
    assert set(prov["scenes"]) == {"t1_2023_03_13", "t2_2025_01_21"}


def test_committed_geotiffs_and_geojsons_share_projected_crs():
    import geopandas as gpd

    from waterchange.analysis import ROOT

    with rasterio.open(ROOT / "outputs" / "change_mask.tif") as src:
        assert src.crs.to_string() == "EPSG:32755"
        assert src.crs.is_projected
        assert abs(src.transform.a) == pytest.approx(20.0)
        assert abs(src.transform.e) == pytest.approx(20.0)

    for geojson_name in ("lake_eildon_aoi.geojson", "control_area.geojson"):
        gdf = gpd.read_file(ROOT / "data" / geojson_name)
        assert gdf.crs.to_string() == "EPSG:32755"
        assert len(gdf) == 1
