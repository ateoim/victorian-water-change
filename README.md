# Victorian Water Surface Change Study — Lake Eildon (Sentinel-2 L2A)

Measures visible water surface area change across **Lake Eildon, Victoria** between two matched, cloud-screened **Sentinel-2B L2A** observations (`2023-03-13` vs `2025-01-21`) on a projected metre grid (`EPSG:32755`, 20 m × 20 m = 400 m²/pixel).

> **Scope & non-volume disclaimer.** This study measures **visible water surface area** only — not reservoir storage volume. It is a standalone geospatial study, independent of any non-georeferenced datasets.

![Lake Eildon MNDWI and Change Mask (2023-03-13 vs 2025-01-21)](outputs/lake_eildon_change.png)

## Measured Results (`outputs/results.json`)

| Metric | Measured Value |
|---|---|
| Coordinate reference system | `EPSG:32755` (WGS 84 / UTM Zone 55S, linear unit metres) |
| Pixel size & area | `20.0 m × 20.0 m` (`400.0 m²` per pixel) |
| Common valid footprint | `953,903 / 967,500` pixels (**98.60% valid**, `381.56 km²`; `13,597` cloud/shadow/no-data pixels excluded) |
| Visible water surface (`2023-03-13`, MNDWI ≥ 0.00) | **`77.83 km²`** |
| Visible water surface (`2025-01-21`, MNDWI ≥ 0.00) | **`72.71 km²`** |
| Net surface area change | **`-5.12 km²` (`-6.58%`)** (`+0.08 km²` gain, `-5.20 km²` loss) |
| Threshold sensitivity (`-0.05` / `0.00` / `+0.05`) | Net change stays tightly bounded: **`-5.09 km²` to `-5.12 km²`** |
| Stable upland control check (`30.11 km²` plateau) | **`0.0044 km²` (`0.015%`)** apparent change |
| 1-pixel (20 m) east misalignment error | **`2.50 km²`** of pure false shoreline change |

### Threshold Sensitivity Sweep

| MNDWI Threshold | Water 2023-03-13 (km²) | Water 2025-01-21 (km²) | Net Change (km²) | Gain (km²) | Loss (km²) |
|---:|---:|---:|---:|---:|---:|
| `-0.05` | 78.21 | 73.11 | -5.09 | 0.08 | 5.18 |
| `0.00` *(primary)* | 77.83 | 72.71 | **-5.12** | 0.08 | 5.20 |
| `+0.05` | 77.45 | 72.35 | -5.10 | 0.08 | 5.18 |

## Engineering Audits Built Into the Pipeline

1. **Usability gate catches real scene defects before area calculation:** During scene selection, an earlier candidate pair (`2020-05-17`, only 1.6% tile-wide cloud) had a localized cloud patch directly over Lake Eildon that dropped common valid coverage to 71.7%, and an alternate orbit (`00:27 UTC`) clipped half the basin at 50.4%. The explicit `min_valid_fraction=0.90` gate rejected both pairs automatically before producing misleading area numbers.
2. **Control-area audit caught a STAC radiometric metadata mismatch:** Initial STAC `raster:bands` metadata listed `offset: -0.1` for Element84's `sentinel-s2-l2a-cogs`, even though the COG pixels already had the Sentinel-2 PB04+ `+1000` DN offset removed. Double-subtracting `-0.1` shifted dark surfaces negative, flipping MNDWI denominator signs and triggering 26.4% false change in the control box. Verifying per-class DN medians, applying `scale=0.0001` only, and clamping physical reflectances to `[0, 1]` dropped control-area noise to **0.015%**.
3. **Why 1-pixel alignment matters on dendritic reservoirs:** Lake Eildon has an intricate branching shoreline. Shifting the 2025 water mask by a single 20 m pixel produces **2.50 km²** of false shoreline change — nearly half the real `-5.12 km²` drawdown.

## Reproduce Locally (Python 3.12)

```powershell
# Windows PowerShell (on macOS/Linux use python3.12 and .venv/bin/python)
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Run all automated tests (synthetic grids, masking, CRS/coverage gates, 1-px shift, committed artefacts)
.\.venv\Scripts\python.exe -m pytest -v

# Re-run analysis on the committed aligned GeoTIFFs (offline)
.\.venv\Scripts\python.exe -m waterchange.analysis

# Optional: re-fetch source COGs from Element84 Earth Search STAC
.\.venv\Scripts\python.exe -m waterchange.fetch
```

### Inspect in QGIS
Open `outputs/change_mask.tif` (`0=NoData`, `1=Persistent dry`, `2=Persistent water`, `3=Water gain`, `4=Water loss`), `outputs/valid_mask.tif`, `data/lake_eildon_aoi.geojson`, and `data/control_area.geojson` directly in [QGIS](https://docs.qgis.org/). All layers share `EPSG:32755`.

## Limitations & What Was Not Validated

- **Surface area, not storage volume:** Visible water extent does not establish reservoir volume change without bathymetric / hypsometric elevation models.
- **Two-date optical snapshot:** Results compare two specific dates (`2023-03-13` and `2025-01-21`). Optical water indices (MNDWI) remain sensitive to shallow-edge turbidity, emergent aquatic vegetation, and steep terrain shadows.
- **Independent validation pending:** No external hydrological gauge record, ground-survey shoreline, or interactive QGIS visual inspection has been cross-checked against these derived masks yet.
- **No causal attribution:** This measurement quantifies visible area difference only; it does not isolate rainfall, releases, or evaporation drivers.

## Provenance, Licensing & Data Attribution

- **Scenes (recorded in `data/provenance.json`):**
  - Date 1: `S2B_55HDU_20230313_0_L2A` (`2023-03-13T00:17:22Z`, Sentinel-2B, tile `MGRS-55HDU`, cloud cover `0.03%`, PB `05.09`)
  - Date 2: `S2B_55HDU_20250121_0_L2A` (`2025-01-21T00:17:19Z`, Sentinel-2B, tile `MGRS-55HDU`, cloud cover `0.61%`, PB `05.11`)
- **Data source & license:** Contains modified Copernicus Sentinel-2 L2A data (2023, 2025), accessed via public AWS Cloud-Optimized GeoTIFFs (`earth-search.aws.element84.com/v1`), open under Copernicus Sentinel Data Terms (ESA / European Union).
- **Authorship & code license:** AI-assisted geospatial engineering study scoped, reviewed, and maintained by `ateoim`. Code is licensed under MIT ([LICENSE](LICENSE)).
