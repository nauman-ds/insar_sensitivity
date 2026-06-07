"""
InSAR sensitivity calculation with shadow and layover analysis.
"""

import numpy as np
import rasterio
import rasterio.profiles
import numba
import datetime
import base64
from functools import partial
from pathlib import Path


# Earth parameters
a = 6378137.0  # Equatorial radius [m]
b = 6356752.314245  # Polar radius [m]


def R_E(lat):
    """
    Calculate Earth radius at given latitude using WGS84 ellipsoid.
    
    Args:
        lat (float or array): Latitude in radians
        
    Returns:
        float or array: Earth radius at given latitude
    """
    return np.sqrt(((a**2 * np.cos(lat))**2 + (b**2 * np.sin(lat))**2) /
                  ((a * np.cos(lat))**2 + (b * np.sin(lat))**2))


@numba.njit(parallel=True, fastmath=True)
def _shadow(h, mask, gamma, incidence, R, rlon, rlat, contaminate=False):
    """
    Calculate shadow mask for a given geometry and incidence angle.
    
    Args:
        h (ndarray): Height array (DEM)
        mask (ndarray): Valid slope mask
        gamma (float): SAR heading angle
        incidence (ndarray): Incidence angle array
        R (ndarray): Earth radius array
        rlon (float): Longitude resolution in radians
        rlat (float): Latitude resolution in radians
        contaminate (bool): Whether to contaminate blocking pixels
        
    Returns:
        ndarray: Shadow mask (0=no shadow, 1=shadow)
    """
    shadow = np.empty_like(h, dtype=np.int8)
    shadow.fill(-1)
    h_max = np.max(h)
    
    for m in numba.prange(h.shape[0]):
        for n in numba.prange(h.shape[1]):
            if not mask[m, n]:
                shadow[m, n] = 0
                continue
                
            rs = min(rlon, rlat)
            dE = np.sin(gamma)*rs
            dN = -np.cos(gamma)*rs
            dNE = R[m, n]*np.arccos(np.cos(dE)*np.cos(dN))
            dU = np.tan(incidence[m, n])*dNE  # Use pixel-specific incidence
            
            _dE = dE/rlon
            _dN = dN/rlat
            
            m_, n_ = 0.0, 0.0
            h_ = h[m, n]
            
            while (m+m_ > 0) and (n+n_ > 0) and (np.rint(m+m_) < h.shape[0] -1) and (np.rint(n+n_) < h.shape[1] -1):
                m_ += _dN
                n_ += _dE
                h_ += dU  # Now dU is scalar per pixel
                
                if h[int(np.rint(m +m_)), int(np.rint(n +n_))] >= h_:
                    shadow[m, n] = 1
                    if contaminate:
                        shadow[int(np.rint(m +m_)), int(np.rint(n +n_))] = 1
                    break
                elif h_ > h_max:
                    shadow[m, n] = 0
                    break
            else:
                if shadow[m, n] < 0:
                    shadow[m, n] = 0
                    
    return shadow


def calculate_shadows_parallel(h, slope_mask, heading_angle, incidence, R, rlon, rlat):
    """
    Calculate shadow and layover masks.
    
    Args:
        h (ndarray): Height array
        slope_mask (ndarray): Valid slope mask
        heading_angle (float): SAR heading angle
        incidence (ndarray): Incidence angle array
        R (ndarray): Earth radius array
        rlon (float): Longitude resolution in radians
        rlat (float): Latitude resolution in radians
        
    Returns:
        ndarray: Combined shadow/layover mask
    """
    shadow1 = _shadow(h, slope_mask, heading_angle+(3/2)*np.pi, 
                     np.pi/2-incidence, R, rlon, rlat, False)
    shadow2 = _shadow(h, slope_mask, heading_angle+np.pi/2, 
                     np.pi/2-incidence, R, rlon, rlat, True)
    return shadow1 + 2*shadow2


def process_dem_with_angles(dem_path, heading_angle, incidence_path, output_path, min_slope=0.17):
    """
    Calculate InSAR sensitivity using exact heading and incidence angles.
    Stores sensitivity, shadow, and layover in three separate bands.
    
    Args:
        dem_path (str): Path to DEM file
        heading_angle (float): Heading angle in radians (for ascending orbit)
        incidence_path (str): Path to incidence angle file
        output_path (str): Path for output sensitivity file
        min_slope (float): Minimum slope threshold in radians (~10 degrees)
    
    Since the exact heading angle is extracted from the metadata file, the calculation automatically 
    differentiates between ascending and descending orbits. Adjust heading for orbit type if heading not read from metadata
    """ 
    effective_heading = heading_angle
    
    with rasterio.open(dem_path) as src:
        profile = partial(rasterio.profiles.DefaultGTiffProfile,
                        count=3,  # sensitivity, shadow, layover
                        crs=src.profile['crs'],
                        width=src.profile['width'],
                        height=src.profile['height'],
                        dtype=np.float32,
                        nbits=16,
                        transform=src.transform,
                        nodata=src.profile['nodata'],
                        compression=rasterio.enums.Compression.lzw)
        
        h = src.read(1).astype(np.float64)
        lon, lat = src.transform * (np.mgrid[:h.shape[1], :h.shape[0]] + 0.5)
        lat = np.deg2rad(lat.T)
        R = R_E(lat)
        rN = R * np.deg2rad(abs(src.transform.e))
        rE = R * np.deg2rad(abs(src.transform.a)) * np.cos(lat)
        
        # Read incidence angle
        with rasterio.open(incidence_path) as src_i:
            incidence = src_i.read(1).astype(np.float64)
        
        # Calculate slopes using Horn's method
        p = np.zeros_like(h, dtype=np.float64)
        q = np.zeros_like(h, dtype=np.float64)
        p[1:-1,1:-1] = ((h[:-2,2:]+2*h[1:-1,2:]+h[2:,2:])-(h[:-2,:-2]+2*h[1:-1,:-2]+h[2:,:-2]))/(8*rE[1:-1,1:-1])
        q[1:-1,1:-1] = ((h[:-2,2:]+2*h[:-2,1:-1]+h[:-2,:-2])-(h[2:,:-2]+2*h[2:,1:-1]+h[2:,2:]))/(8*rN[1:-1,1:-1])
        
        slope_mask = np.hypot(p, q) >= np.tan(min_slope)
        
        # Calculate sensitivity
        p2, q2 = p**2, q**2
        S_denom = np.sqrt((1+p2+q2)*(p2+q2))
        S_a = (p2+q2)/S_denom
        del p2, q2
        
        S_b = (-p*np.cos(effective_heading)+q*np.sin(effective_heading))/S_denom
        S = np.abs(S_a*np.cos(incidence)+S_b*np.sin(incidence))
        
        # Calculate shadows
        rlon = np.deg2rad(abs(src.transform.a))
        rlat = np.deg2rad(abs(src.transform.e))
        ShL = calculate_shadows_parallel(h, slope_mask, effective_heading, incidence, R, rlon, rlat)
        
        # Set sensitivity to 0 in shadowed/layover areas
        S[ShL > 0] = 0
        S[~slope_mask] = np.nan
        
        # Extract shadow and layover
        shadow = (ShL & 1).astype(np.float32)
        layover = ((ShL & 2) >> 1).astype(np.float32)
        
        # Ensure output directory exists
        output_dir = Path(output_path).parent
        output_dir.mkdir(exist_ok=True, parents=True)
        
        with rasterio.open(output_path, 'w', **profile()) as dst:
            dst.write(S.astype(np.float32), 1)      # Band 1: Sensitivity
            dst.write(shadow, 2)                    # Band 2: Shadow
            dst.write(layover, 3)                   # Band 3: Layover
            
            bins = np.linspace(0, 1, 51)
            r2 = rN * rE
            _to_str = lambda a: base64.standard_b64encode(a.tobytes()).decode('ASCII')
            dst.update_tags(ns='SIDX',
                          bins=_to_str(bins),
                          S=_to_str(np.histogram(S, bins=bins, weights=r2, density=False)[0]),
                          Sh=(ShL & 1).mean(),
                          L=(ShL & 2).mean(),
                          generated=datetime.datetime.now().astimezone().isoformat())


# def batch_process_sensitivity(interferogram_names, heading_angles, dem_path="dem_clipped.tif", 
#                              input_dir="./extracted_data"):
#     """
#     Process sensitivity for multiple interferograms in batch.
    
#     Args:
#         interferogram_names (list): List of interferogram directory names
#         heading_angles (list): List of heading angles corresponding to interferograms
#         dem_path (str): Path to clipped DEM
#         input_dir (str): Base directory containing interferogram folders

#     """
#     for i, interferogram_name in enumerate(interferogram_names):
#         heading_angle = heading_angles[i]
#         angle_path = f'{input_dir}/{interferogram_name}/{interferogram_name}_angle_processed.tif'
#         output_path = f'{input_dir}/{interferogram_name}/{interferogram_name}_sensitivity.tif'
        
#         print(f"Processing ({i+1}/{len(interferogram_names)})... ")
#         process_dem_with_angles(dem_path, heading_angle, angle_path, output_path)
#         print(f"Completed {i+1}th Sensitivity Calculation")

if __name__ == "__main__":
    process_dem_with_angles(
        dem_path="dem_clipped.tif",
        heading_angle=-0.225, # for Sentinal 1 Ascending Orbit
        incidence_path="angle_processed.tif",
        output_path="output_sensitivity.tif"
    )