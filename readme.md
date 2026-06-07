# InSAR Sensitivity Calculator

Computes per-pixel InSAR sensitivity to surface displacement, along with shadow and layover masks, from Sentinel-1 Burst Processing Products (ASF HyP3 / BURST workflow).

---

## Overview

Given a DEM and a per-pixel incidence angle raster (both co-registered to the same grid), this module:

1. Computes terrain slope via **Horn's method**
2. Evaluates the **LOS projection sensitivity** of each pixel to surface displacement
3. Identifies **shadow** and **layover** regions via ray-tracing along the SAR look direction
4. Writes a 3-band GeoTIFF: `[sensitivity | shadow | layover]`
5. Embeds a weighted sensitivity histogram (by pixel area) in the GeoTIFF metadata (`SIDX` namespace)

Shadow and layover pixels are assigned sensitivity = 0. Pixels below `min_slope` are masked as `NaN`.

---

## Input Requirements

| Input | Description |
|---|---|
| `dem_path` | GeoTIFF DEM, single band, metres. Must be co-registered with incidence angle raster. |
| `incidence_path` | GeoTIFF of per-pixel incidence angles in **radians**. Produced by ASF HyP3 burst processing (`*_angle_processed.tif`). |
| `heading_angle` | SAR platform heading in **radians**. Extracted from burst metadata. Ascending ~-0.225 rad; Descending ~-2.916 rad. |
| `output_path` | Destination GeoTIFF path. |

> **CRS / Grid**: The DEM and incidence raster must share the same CRS and pixel grid. No reprojection is performed internally.

---

## Output

A 3-band LZW-compressed GeoTIFF (`float32`, `nbits=16`):

| Band | Content | Values |
|---|---|---|
| 1 | Sensitivity | 0–1 (NaN = below slope threshold) |
| 2 | Shadow mask | 0 = none, 1 = shadow |
| 3 | Layover mask | 0 = none, 1 = layover |

### Metadata Tags (`SIDX` namespace)

| Tag | Description |
|---|---|
| `bins` | Histogram bin edges (base64-encoded `float64` array, 51 values, 0–1) |
| `S` | Area-weighted sensitivity histogram counts (base64-encoded `float64`, 50 bins) |
| `Sh` | Mean shadow fraction (scalar) |
| `L` | Mean layover fraction (scalar) |
| `generated` | ISO 8601 timestamp with timezone |

Decode histogram data:
```python
import base64, numpy as np
bins = np.frombuffer(base64.standard_b64decode(tags['bins']), dtype=np.float64)
S    = np.frombuffer(base64.standard_b64decode(tags['S']),    dtype=np.float64)
```

---

## Usage

### Single Scene

```python
from exact_sensitivity import process_dem_with_angles

process_dem_with_angles(
    dem_path="dem_clipped.tif",
    heading_angle=-0.225,           # radians; ascending ~-0.225, descending ~-2.916
    incidence_path="S1_20230101_angle_processed.tif",
    output_path="S1_20230101_sensitivity.tif",
    min_slope=0.17                  # ~10 degrees
)
```

### Batch Processing

> **Note**: `batch_process_sensitivity` is currently commented out in the script. Uncomment to use.

```python
from exact_sensitivity import batch_process_sensitivity

interferogram_names = ["S1_20230101_20230113", "S1_20230113_20230125"]
heading_angles      = [-0.5934, -2.5482]       # one per scene

batch_process_sensitivity(
    interferogram_names=interferogram_names,
    heading_angles=heading_angles,
    dem_path="dem_clipped.tif",
    input_dir="./extracted_data"
)
```

Expected directory layout:
```
extracted_data/
└── S1_20230101_20230113/
    ├── S1_20230101_20230113_angle_processed.tif   ← input
    └── S1_20230101_20230113_sensitivity.tif        ← output (created)
```

---

## Sensitivity Model

Sensitivity *S* is defined as the absolute cosine of the angle between the surface normal and the LOS unit vector:

$$S = \left| \frac{(p^2+q^2)}{\sqrt{(1+p^2+q^2)(p^2+q^2)}} \cos\theta_i + \frac{-p\cos\psi + q\sin\psi}{\sqrt{(1+p^2+q^2)(p^2+q^2)}} \sin\theta_i \right|$$

where:
- $p, q$ — East and North terrain slope components (Horn's method, metric units)
- $\theta_i$ — local incidence angle (radians)
- $\psi$ — effective SAR heading angle (radians)

*S* = 1 for a surface perfectly perpendicular to LOS; *S* = 0 for a surface parallel to LOS or in shadow/layover.

---

## Shadow & Layover Algorithm

Ray-tracing is performed in the range–azimuth direction using Numba JIT-compiled parallel loops (`_shadow`). Two passes are run:

| Pass | Heading offset | Incidence offset | `contaminate` | Detects |
|---|---|---|---|---|
| 1 | `heading + 3π/2` | `π/2 - θ_i` | False | Shadow |
| 2 | `heading + π/2` | `π/2 - θ_i` | True | Layover (blocking pixel also flagged) |

The combined mask `ShL` encodes: bit 0 = shadow, bit 1 = layover.

---

## Dependencies

```
numpy
numba
rasterio
```

Numba will JIT-compile `_shadow` on first call; subsequent calls use the cached binary.

---

## Parameters Reference

| Parameter | Default | Description |
|---|---|---|
| `min_slope` | `0.17` rad (~10°) | Pixels below this slope are excluded (NaN) |
| `contaminate` | `False` (shadow), `True` (layover) | Whether the blocking pixel is also flagged |

---

## Notes

- Heading angle sign convention follows the standard geodetic bearing (clockwise from North). ASF HyP3 metadata provides heading in degrees; convert with `np.deg2rad()` before passing.
- The Earth radius at each pixel is computed from the WGS84 ellipsoid, used to convert angular pixel spacing to metric distances for slope and ray-step calculations.
- Area weights in the histogram use $r_N \times r_E$ (metric pixel dimensions), giving an area-representative sensitivity distribution.