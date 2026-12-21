import abc
import copy
import glob
import logging
import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta

import netCDF4
import numpy as np
import pandas as pd
import xarray as xr
from bronx.stdtypes.date import Date
from edelassim.filter import effective_sample_size, point_particle_filter

# from edelassim.visualization.static_files import get_viirs
from edelassim.visualization.static_files import dem_file, get_viirs, mask, topography_data_folder
from numpy.random import PCG64, Generator
from scipy.special import logsumexp
from snowtools.tools.particle_filter import EdelweissParticleFilter, EdelweissParticleFilterModif, ParticleFilterConfig

if __name__ == "__main__":
    simulation_folder = "/home/imperatoren/work/edelweiss_assimilation/simulations/postprocess/reanalysis/"
    xpid = "assim_viirs_cloudcover055_wy2122_python_secant"
    # period_start, period_end = datetime(year=2022, month=1, day=14, hour=12), datetime(year=2022, month=1, day=17, hour=12)
    date = datetime(year=2022, month=1, day=17, hour=12)
    period_start, period_end = date - timedelta(days=1) + timedelta(hours=1), date
    period = slice(period_start, period_end)
    aoi_bound = 935266, 6439933, 959474, 6445036

    dem_250m = (
        xr.open_dataarray(dem_file).sel(band=1).sel(x=slice(aoi_bound[0], aoi_bound[2]), y=slice(aoi_bound[3], aoi_bound[1]))
    )
    aspect_250m = (
        xr.open_dataarray(f"{topography_data_folder}/250m/ASP_GR_L93_250m.tif")
        .sel(band=1)
        .sel(x=slice(aoi_bound[0], aoi_bound[2]), y=slice(aoi_bound[3], aoi_bound[1]))
    )
    slope_da = xr.open_dataarray(f"{topography_data_folder}/250m/SLP_GR_L93_250m.tif").sel(band=1)

    # Align DEM and aspect onto the exact (y, x) grid of soda_obs
    dem_aligned = dem_250m
    aspect_aligned = aspect_250m

    # Build topographic mask
    alt_mask = (dem_aligned >= 700) & (dem_aligned <= 1500)
    aspect_mask = (aspect_aligned >= 157.5) | (aspect_aligned <= 202.5)
    target_mask = alt_mask & aspect_mask

    # target_mask_flat = target_mask.values.flatten()

    background = (
        xr.open_dataset(f"{simulation_folder}/{xpid}/spatial.nc")
        .sel(member=slice(0, None))
        .sel(time=period)
        .sortby("y", ascending=True)
    )

    background = background.assign({"snow_thickness": background.data_vars["DSN_T_ISBA"] * np.cos(np.deg2rad(slope_da))})
    background_path = "background.nc"
    if os.path.exists(background_path):
        os.remove(background_path)
    background.to_netcdf(background_path)
    observation_path = "fsc_obs.nc"
    if os.path.exists(observation_path):
        os.remove(observation_path)
    get_viirs(period=period).sortby("y", ascending=True).where(1 - mask).to_netcdf("fsc_obs.nc")

    pf = EdelweissParticleFilterModif(
        assim_date=date,
        config=ParticleFilterConfig(inflation=True, observation_uncertainty="constant"),
    )
    # pf = EdelweissParticleFilter(
    #     assim_date=Date(date),
    #     config=ParticleFilterConfig(inflation=True, observation_uncertainty="constant"),
    # )

    pf.run()
    background.data_vars["DSN_T_ISBA"].loc[{"time": date}][:] = xr.open_dataset("analysis.nc").data_vars["DSN_T_ISBA"].values
    background.to_netcdf(f"{simulation_folder}/temporal_window_no_infl/spatial.nc")
