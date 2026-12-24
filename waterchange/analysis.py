"""Projected raster water-surface change analysis, sensitivity, and misalignment audit.

Design rules:
- Requires a projected coordinate system with metre linear units (rejects geographic degree CRSs).
- Keeps no-data / cloud / shadow pixels strictly distinct from dry land.
- Enforces an explicit minimum common-valid-footprint usability gate before reporting change.
- Derives area directly from the raster's actual affine transform (pixel_width * pixel_height).
- Quantifies threshold sensitivity, a stable upland control area, and the false shoreline
  change caused by a deliberate 1-pixel misalignment.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
from rasterio.features import geometry_mask

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

# Sentinel-2 Scene Classification Layer (SCL) valid clear land/water classes:
# 4 = Vegetation, 5 = Bare soils / Not vegetated, 6 = Water, 7 = Unclassified.
# Excludes: 0=NoData, 1=Saturated, 2=Dark/Cast Shadow, 3=Cloud Shadow,
# 8=Cloud Med, 9=Cloud High, 10=Thin Cirrus, 11=Snow/Ice.
VALID_SCL_CLASSES = (4, 5, 6, 7)

# Categorical change raster codes (QGIS-friendly uint8 with nodata=0):
CODE_NODATA = 0
CODE_PERSISTENT_DRY = 1
CODE_PERSISTENT_WATER = 2
CODE_WATER_GAIN = 3
CODE_WATER_LOSS = 4


class PairUsabilityError(ValueError):
    """Raised when an observation pair fails CRS, grid alignment, or valid-coverage checks."""


@dataclass(frozen=True)
class ThresholdSummary:
    threshold: float
    water_t1_km2: float
    water_t2_km2: float
    net_change_km2: float
    gain_km2: float
    loss_km2: float


@dataclass(frozen=True)
class ChangeReport:
    crs: str
    pixel_size_m: tuple[float, float]
    pixel_area_m2: float
    total_pixels: int
    common_valid_pixels: int
    excluded_pixels: int
    valid_fraction: float
    valid_footprint_km2: float
    primary_threshold: float
    water_t1_km2: float
    water_t2_km2: float
    net_change_km2: float
    net_change_pct: float | None
    water_gain_km2: float
    water_loss_km2: float
    sensitivity: list[ThresholdSummary]
    control_valid_km2: float | None
    control_change_km2: float | None
    control_change_pct: float | None
    misaligned_1px_false_change_km2: float
    note: str


def pixel_area_m2(transform: rasterio.Affine) -> tuple[float, float, float]:
    """Return (dx_m, dy_m, area_m2) from an affine transform."""
    dx = abs(float(transform.a))
    dy = abs(float(transform.e))
    return dx, dy, dx * dy


def compute_mndwi(green: np.ndarray, swir16: np.ndarray) -> np.ndarray:
    """Compute Modified Normalized Difference Water Index: (Green - SWIR1) / (Green + SWIR1).

    Clamps finite Sentinel-2 PB04+ offset-corrected reflectances to physical [0, 1] bounds
    so slightly negative dark-surface reflectances cannot flip the denominator sign.
    """
    g = np.clip(green.astype(np.float64), 0.0, 1.0)
    s = np.clip(swir16.astype(np.float64), 0.0, 1.0)
    denom = g + s
    out = np.full(g.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(green) & np.isfinite(swir16) & (denom > 1e-6)
    out[valid] = ((g[valid] - s[valid]) / denom[valid]).astype(np.float32)
    return out


def build_valid_mask(mndwi: np.ndarray, scl: np.ndarray) -> np.ndarray:
    """True only where MNDWI is finite and SCL is a clear land/water class."""
    scl_int = np.where(np.isfinite(scl), np.rint(scl), 0).astype(np.int16)
    return np.isfinite(mndwi) & np.isin(scl_int, VALID_SCL_CLASSES)


def classify_change(
    mndwi_t1: np.ndarray,
    mndwi_t2: np.ndarray,
    common_valid: np.ndarray,
    threshold: float,
    area_m2: float,
) -> tuple[np.ndarray, ThresholdSummary]:
    """Classify water change on the common valid footprint, keeping no-data distinct from dry land."""
    w1 = common_valid & (mndwi_t1 >= threshold)
    w2 = common_valid & (mndwi_t2 >= threshold)

    code = np.full(mndwi_t1.shape, CODE_NODATA, dtype=np.uint8)
    code[common_valid & (~w1) & (~w2)] = CODE_PERSISTENT_DRY
    code[common_valid & w1 & w2] = CODE_PERSISTENT_WATER
    code[common_valid & (~w1) & w2] = CODE_WATER_GAIN
    code[common_valid & w1 & (~w2)] = CODE_WATER_LOSS

    km2_per_px = area_m2 / 1_000_000.0
    t1_km2 = float(w1.sum()) * km2_per_px
    t2_km2 = float(w2.sum()) * km2_per_px
    gain_km2 = float((code == CODE_WATER_GAIN).sum()) * km2_per_px
    loss_km2 = float((code == CODE_WATER_LOSS).sum()) * km2_per_px

    return code, ThresholdSummary(
        threshold=threshold,
        water_t1_km2=round(t1_km2, 4),
        water_t2_km2=round(t2_km2, 4),
        net_change_km2=round(t2_km2 - t1_km2, 4),
        gain_km2=round(gain_km2, 4),
        loss_km2=round(loss_km2, 4),
    )


def measure_one_pixel_misalignment(
    water_mask: np.ndarray,
    valid_mask: np.ndarray,
    area_m2: float,
) -> float:
    """Shift a water mask by 1 pixel east to quantify false shoreline change from misalignment."""
    if water_mask.shape[1] < 2:
        return 0.0
    overlap_valid = valid_mask[:, 1:] & valid_mask[:, :-1]
    disagree = overlap_valid & (water_mask[:, 1:] != water_mask[:, :-1])
    return round(float(disagree.sum()) * (area_m2 / 1_000_000.0), 4)


def analyze_pair(
    t1_path: Path,
    t2_path: Path,
    output_dir: Path,
    control_geojson: Path | None = None,
    primary_threshold: float = 0.0,
    sensitivity_thresholds: tuple[float, ...] = (-0.05, 0.0, 0.05),
    min_valid_fraction: float = 0.90,
) -> ChangeReport:
    """Validate alignment, compute water change, sensitivity, control check, and save QGIS outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)

    with rasterio.open(t1_path) as src1, rasterio.open(t2_path) as src2:
        if src1.crs is None or src2.crs is None:
            raise PairUsabilityError("Both rasters must carry a defined coordinate reference system.")
        if not src1.crs.is_projected or not src2.crs.is_projected:
            raise PairUsabilityError(
                f"Projected CRS in metres is required; got {src1.crs} and {src2.crs}."
            )
        if src1.crs != src2.crs:
            raise PairUsabilityError(f"CRS mismatch: {src1.crs} != {src2.crs}.")
        if src1.shape != src2.shape or src1.transform != src2.transform:
            raise PairUsabilityError(
                "Grid alignment mismatch: rasters must share exact shape and affine transform."
            )

        crs_str = src1.crs.to_string()
        transform = src1.transform
        dx, dy, px_area = pixel_area_m2(transform)
        g1, s1, scl1 = src1.read(1), src1.read(2), src1.read(3)
        g2, s2, scl2 = src2.read(1), src2.read(2), src2.read(3)

    mndwi1 = compute_mndwi(g1, s1)
    mndwi2 = compute_mndwi(g2, s2)
    valid1 = build_valid_mask(mndwi1, scl1)
    valid2 = build_valid_mask(mndwi2, scl2)
    common_valid = valid1 & valid2

    total_px = int(common_valid.size)
    valid_px = int(common_valid.sum())
    excluded_px = total_px - valid_px
    valid_fraction = valid_px / total_px if total_px else 0.0

    if valid_fraction < min_valid_fraction:
        raise PairUsabilityError(
            f"Common valid pixel fraction ({valid_fraction:.1%}) is below required minimum ({min_valid_fraction:.1%})."
        )

    change_code, primary = classify_change(mndwi1, mndwi2, common_valid, primary_threshold, px_area)
    sensitivity = [
        classify_change(mndwi1, mndwi2, common_valid, th, px_area)[1]
        for th in sensitivity_thresholds
    ]

    # Stable control area check (away from shoreline).
    control_valid_km2: float | None = None
    control_change_km2: float | None = None
    control_change_pct: float | None = None
    if control_geojson is not None and control_geojson.is_file():
        ctrl_gdf = gpd.read_file(control_geojson).to_crs(crs_str)
        inside_ctrl = geometry_mask(
            ctrl_gdf.geometry,
            out_shape=common_valid.shape,
            transform=transform,
            invert=True,
        )
        ctrl_valid = inside_ctrl & common_valid
        ctrl_changed = ctrl_valid & ((change_code == CODE_WATER_GAIN) | (change_code == CODE_WATER_LOSS))
        km2_per_px = px_area / 1_000_000.0
        control_valid_km2 = round(float(ctrl_valid.sum()) * km2_per_px, 4)
        control_change_km2 = round(float(ctrl_changed.sum()) * km2_per_px, 4)
        control_change_pct = (
            round(100.0 * float(ctrl_changed.sum()) / float(ctrl_valid.sum()), 3)
            if ctrl_valid.sum() > 0
            else None
        )

    # Quantify false shoreline change introduced by a 1-pixel east shift of Date 2 against itself.
    w2_mask = common_valid & (mndwi2 >= primary_threshold)
    misaligned_km2 = measure_one_pixel_misalignment(w2_mask, common_valid, px_area)

    # Save QGIS-inspectable GeoTIFFs (change mask + valid mask + MNDWI layers).
    base_profile = {
        "driver": "GTiff",
        "height": common_valid.shape[0],
        "width": common_valid.shape[1],
        "count": 1,
        "crs": crs_str,
        "transform": transform,
        "compress": "deflate",
    }
    with rasterio.open(output_dir / "change_mask.tif", "w", dtype="uint8", nodata=CODE_NODATA, **base_profile) as dst:
        dst.write(change_code, 1)
    with rasterio.open(output_dir / "valid_mask.tif", "w", dtype="uint8", nodata=255, **base_profile) as dst:
        dst.write(common_valid.astype(np.uint8), 1)
    with rasterio.open(output_dir / "mndwi_t1.tif", "w", dtype="float32", nodata=np.nan, **base_profile) as dst:
        dst.write(np.where(common_valid, mndwi1, np.nan).astype(np.float32), 1)
    with rasterio.open(output_dir / "mndwi_t2.tif", "w", dtype="float32", nodata=np.nan, **base_profile) as dst:
        dst.write(np.where(common_valid, mndwi2, np.nan).astype(np.float32), 1)

    _save_summary_figure(mndwi1, mndwi2, change_code, common_valid, output_dir / "lake_eildon_change.png")

    net_pct = (
        round(100.0 * primary.net_change_km2 / primary.water_t1_km2, 2)
        if primary.water_t1_km2 > 0
        else None
    )
    report = ChangeReport(
        crs=crs_str,
        pixel_size_m=(dx, dy),
        pixel_area_m2=px_area,
        total_pixels=total_px,
        common_valid_pixels=valid_px,
        excluded_pixels=excluded_px,
        valid_fraction=round(valid_fraction, 5),
        valid_footprint_km2=round(valid_px * px_area / 1_000_000.0, 4),
        primary_threshold=primary_threshold,
        water_t1_km2=primary.water_t1_km2,
        water_t2_km2=primary.water_t2_km2,
        net_change_km2=primary.net_change_km2,
        net_change_pct=net_pct,
        water_gain_km2=primary.gain_km2,
        water_loss_km2=primary.loss_km2,
        sensitivity=sensitivity,
        control_valid_km2=control_valid_km2,
        control_change_km2=control_change_km2,
        control_change_pct=control_change_pct,
        misaligned_1px_false_change_km2=misaligned_km2,
        note=(
            "Visible water surface area only — not reservoir storage volume. "
            "No-data, cloud, and shadow pixels are masked and kept distinct from dry land."
        ),
    )
    (output_dir / "results.json").write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    return report


def _save_summary_figure(
    mndwi1: np.ndarray,
    mndwi2: np.ndarray,
    change_code: np.ndarray,
    common_valid: np.ndarray,
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=150)

    axes[0].imshow(np.where(common_valid, mndwi1, np.nan), cmap="RdBu", vmin=-0.6, vmax=0.6)
    axes[0].set_title("Date 1: MNDWI (2023-03-13)")
    axes[0].axis("off")

    axes[1].imshow(np.where(common_valid, mndwi2, np.nan), cmap="RdBu", vmin=-0.6, vmax=0.6)
    axes[1].set_title("Date 2: MNDWI (2025-01-21)")
    axes[1].axis("off")

    # Palette: 0=NoData (grey), 1=Dry (tan), 2=Persistent Water (navy), 3=Gain (cyan), 4=Loss (red)
    rgb = np.zeros((*change_code.shape, 3), dtype=np.float32)
    rgb[change_code == CODE_NODATA] = [0.75, 0.75, 0.75]
    rgb[change_code == CODE_PERSISTENT_DRY] = [0.91, 0.89, 0.84]
    rgb[change_code == CODE_PERSISTENT_WATER] = [0.09, 0.28, 0.56]
    rgb[change_code == CODE_WATER_GAIN] = [0.0, 0.75, 0.72]
    rgb[change_code == CODE_WATER_LOSS] = [0.88, 0.27, 0.24]
    axes[2].imshow(rgb)
    axes[2].set_title("Change Mask (Navy=Both, Cyan=Gain, Red=Loss, Grey=Excluded)")
    axes[2].axis("off")

    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    data_dir = ROOT / "data"
    out_dir = ROOT / "outputs"
    rep = analyze_pair(
        t1_path=data_dir / "t1_2023_03_13.tif",
        t2_path=data_dir / "t2_2025_01_21.tif",
        output_dir=out_dir,
        control_geojson=data_dir / "control_area.geojson",
    )
    print(json.dumps(asdict(rep), indent=2))
