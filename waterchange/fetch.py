"""Fetch real dated Sentinel-2 L2A COG windows over Lake Eildon, Victoria.

Reads only the compact Lake Eildon AOI window from public Sentinel-2 L2A
Cloud-Optimized GeoTIFFs (EPSG:32755, UTM Zone 55S, linear unit metres) via
HTTP range requests, aligns all bands (B03 Green, B11 SWIR1, SCL mask) to a
canonical 20 m projected grid, and writes provenance + GeoJSON AOI/control masks.

Keep completely independent of the UCI Seismic-Bumps study (no coordinates are
ever invented for seismic records).
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject, transform_bounds
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

STAC_URL = "https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items"

# Matched same-sensor (Sentinel-2B), same-orbit (00:17 UTC), same-tile (MGRS-55HDU),
# full-swath Collection 1 (PB05) clear (<0.61% cloud) scenes over Lake Eildon, Victoria.
SCENES = {
    "t1_2023_03_13": "S2B_55HDU_20230313_0_L2A",
    "t2_2025_01_21": "S2B_55HDU_20250121_0_L2A",
}

# Fixed AOI: Lake Eildon (Main Basin, Delatite & Goulburn arms), full-swath MGRS-55HDU.
AOI_WGS84 = (145.88, -37.25, 146.12, -37.09)

# Fixed upland control box on the dry north-east plateau well away from the reservoir shoreline.
CONTROL_WGS84 = (146.04, -37.16, 146.10, -37.11)

TARGET_EPSG = 32755
TARGET_RES_M = 20.0


def _fetch_item(item_id: str) -> dict:
    url = f"{STAC_URL}/{item_id}"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _snap_bounds(bounds: tuple[float, float, float, float], res: float) -> tuple[float, float, float, float]:
    left, bottom, right, top = bounds
    return (
        np.floor(left / res) * res,
        np.floor(bottom / res) * res,
        np.ceil(right / res) * res,
        np.ceil(top / res) * res,
    )


def _clip_band_to_grid(
    href: str,
    dst_transform,
    dst_crs: str,
    width: int,
    height: int,
    resampling: Resampling,
    dtype,
    dst_nodata,
) -> np.ndarray:
    with rasterio.open(href) as src:
        dst = np.full((height, width), dst_nodata, dtype=dtype)
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=dst_nodata,
            resampling=resampling,
        )
        return dst


def fetch_lake_eildon(data_dir: Path = DATA_DIR) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    dst_crs = f"EPSG:{TARGET_EPSG}"

    raw_bounds = transform_bounds("EPSG:4326", dst_crs, *AOI_WGS84)
    left, bottom, right, top = _snap_bounds(raw_bounds, TARGET_RES_M)
    width = round((right - left) / TARGET_RES_M)
    height = round((top - bottom) / TARGET_RES_M)
    transform = from_bounds(left, bottom, right, top, width, height)

    # Save reproducible AOI and control-area GeoJSONs in projected CRS.
    aoi_gdf = gpd.GeoDataFrame(
        {"name": ["Lake Eildon AOI"], "purpose": ["reservoir_surface_change"]},
        geometry=[box(left, bottom, right, top)],
        crs=dst_crs,
    )
    aoi_gdf.to_file(data_dir / "lake_eildon_aoi.geojson", driver="GeoJSON")

    ctrl_bounds = transform_bounds("EPSG:4326", dst_crs, *CONTROL_WGS84)
    ctrl_gdf = gpd.GeoDataFrame(
        {"name": ["Upland Control Box"], "purpose": ["unchanged_control_check"]},
        geometry=[box(*ctrl_bounds)],
        crs=dst_crs,
    )
    ctrl_gdf.to_file(data_dir / "control_area.geojson", driver="GeoJSON")

    provenance: dict = {
        "study": "Victorian Water Surface Change — Lake Eildon",
        "stac_catalog": "https://earth-search.aws.element84.com/v1",
        "collection": "sentinel-2-l2a",
        "license": "Copernicus Sentinel Data Terms (open public data, ESA/European Union)",
        "target_crs": dst_crs,
        "resolution_m": TARGET_RES_M,
        "grid_shape": [height, width],
        "bounds_projected_m": [float(left), float(bottom), float(right), float(top)],
        "aoi_wgs84": list(AOI_WGS84),
        "control_wgs84": list(CONTROL_WGS84),
        "scenes": {},
    }

    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
        for key, item_id in SCENES.items():
            item = _fetch_item(item_id)
            props = item["properties"]
            assets = item["assets"]
            green_href = assets["green"]["href"]
            swir_href = assets["swir16"]["href"]
            scl_href = assets["scl"]["href"]

            # Element84 sentinel-s2-l2a-cogs already remove the PB04+ 1000 DN offset
            # in the COG pixels (verified via per-class water/vegetation DN medians),
            # even though STAC raster:bands may still list offset=-0.1. Apply scale=0.0001 only.
            g_scale, g_off = 0.0001, 0.0
            s_scale, s_off = 0.0001, 0.0

            green_dn = _clip_band_to_grid(
                green_href, transform, dst_crs, width, height, Resampling.average, np.uint16, 0
            )
            swir_dn = _clip_band_to_grid(
                swir_href, transform, dst_crs, width, height, Resampling.nearest, np.uint16, 0
            )
            scl = _clip_band_to_grid(
                scl_href, transform, dst_crs, width, height, Resampling.nearest, np.uint8, 0
            )

            # Convert DN to surface reflectance float32, preserving DN==0 as NaN.
            green_sr = np.where(green_dn == 0, np.nan, green_dn.astype(np.float32) * g_scale + g_off).astype(np.float32)
            swir_sr = np.where(swir_dn == 0, np.nan, swir_dn.astype(np.float32) * s_scale + s_off).astype(np.float32)

            out_tif = data_dir / f"{key}.tif"
            profile = {
                "driver": "GTiff",
                "height": height,
                "width": width,
                "count": 3,
                "dtype": "float32",
                "crs": dst_crs,
                "transform": transform,
                "nodata": np.nan,
                "compress": "deflate",
            }
            with rasterio.open(out_tif, "w", **profile) as dst:
                dst.write(green_sr, 1)
                dst.write(swir_sr, 2)
                dst.write(scl.astype(np.float32), 3)
                dst.set_band_description(1, "B03_green_sr")
                dst.set_band_description(2, "B11_swir16_sr")
                dst.set_band_description(3, "SCL_class")

            provenance["scenes"][key] = {
                "product_id": item_id,
                "datetime": props.get("datetime"),
                "platform": props.get("platform"),
                "grid_code": props.get("grid:code"),
                "cloud_cover_pct": props.get("eo:cloud_cover"),
                "processing_baseline": props.get("s2:processing_baseline"),
                "green_scale_offset": [g_scale, g_off],
                "swir16_scale_offset": [s_scale, s_off],
                "source_assets": {"green": green_href, "swir16": swir_href, "scl": scl_href},
                "local_geotiff": str(out_tif.relative_to(ROOT)),
            }

    prov_path = data_dir / "provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return prov_path


if __name__ == "__main__":
    path = fetch_lake_eildon()
    print(f"Saved Lake Eildon rasters and provenance to {path}")
