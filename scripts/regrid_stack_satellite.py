"""Scripts used for generation of an homogenous time stack of satellite data on EDELWEISS grid."""

import glob
import logging
from datetime import datetime
from turtle import pd

import pandas as pd
import xarray as xr
from mountain_data_binner.mountain_binner import MountainBinnerConfig
from ndsi_fsc_calibration.regrid import S2TheiaRegrid

from edelassim.grids import EdelweissGrandesRoussesGrid, GrandesRoussesGrid20m
from edelassim.observations import fsc_sza_unc_processing
from edelassim.visualization.static_files import forest_mask_path, topography_data_folder

logger = logging.getLogger("logger")
logging.basicConfig(level=logging.INFO)


def list_viirs_composite_obs_files(input_folder: str):
    obs_file_list = glob.glob(f"{input_folder}/202*/*/*.nc")
    dates = pd.date_range(start="2021/11/01", end="2022/06/30", freq="D")
    obs_file_list_out = []

    for d in dates:
        date_obs_files = [obs_f for obs_f in obs_file_list if d.strftime("%Y%m%d") in obs_f]
        found = False
        for do in date_obs_files:
            if "all" in do:
                obs_to_append = do
                found = True
            elif "npp" in do and not found:
                obs_to_append = do
                found = True
            elif "noaa20" in do and not found:
                obs_to_append = do
        obs_file_list_out.append(obs_to_append)
    return obs_file_list_out


if __name__ == "__main__":
    sensor = "VIIRS"

    #################################### Sentinel-2 regridding ####################################
    if "S2" in sensor:
        folder = "/home/imperatoren/work/edelweiss_assimilation/data/grandesrousses/snow_cover/s2_theia/LIS_FSC_PREOP"
        aoi_files = (
            "/home/imperatoren/work/edelweiss_assimilation/data/grandesrousses/auxiliary/vectorial/grandesrousses_bbox.shp"
        )
        output_folder = "/home/imperatoren/work/edelweiss_assimilation/observations/granderousses/s2"
        grid = GrandesRoussesGrid20m()

        # Mosaic Sentinel-2 tiles
        regridder = S2TheiaRegrid(output_grid=grid, data_folder=folder, output_folder=output_folder)
        out_dataset = regridder.create_time_series(
            roi_shapefile=aoi_files,
            start_date=datetime(year=2021, month=8, day=1),
            end_date=datetime(year=2022, month=7, day=31),
        )
        out_dataset.to_netcdf(f"{output_folder}/spatial.nc")

    #################################### VIIRS regridding ####################################

    if "VIIRS" in sensor:
        input_folder = "/home/imperatoren/work/edelweiss_assimilation/data/france/mf_snow_cover/cms"
        output_folder = "/home/imperatoren/work/edelweiss_assimilation/observations/grandesrousses250m/meteofrance"

        aspect_map_path = f"{topography_data_folder}/250m/ASP_GR_L93_250m.tif"
        slope_map_path = f"{topography_data_folder}/250m/SLP_GR_L93_250m.tif"

        config = MountainBinnerConfig(
            slope_map_path=slope_map_path, aspect_map_path=aspect_map_path, forest_mask_path=forest_mask_path
        )
        edelweiss_grandesrousses_grid = EdelweissGrandesRoussesGrid()

        rmse_mapping_file = "/home/imperatoren/work/VIIRS_S2_comparison/viirsnow/output_folder/version_zenodo/main_text/wy_2024_2025/mf-fsc-vmp-l3_utm_375m/results/error_lookup_table.nc"
        rmse_mapping = xr.open_dataset(rmse_mapping_file).data_vars["rmse"]

        viirs_files = list_viirs_composite_obs_files(input_folder=input_folder)
        viirs_grandesrousses_reprojected = []
        for f in viirs_files:
            logger.info(f)
            reprojected_observations = fsc_sza_unc_processing(
                obs_file=f, rmse_mapping=rmse_mapping, mountain_binner_config=config
            )
            if reprojected_observations is not None:
                viirs_grandesrousses_reprojected.append(reprojected_observations)

        viirs_grandesrousses = xr.concat(viirs_grandesrousses_reprojected, dim="time")
        viirs_grandesrousses.to_netcdf(f"{output_folder}/spatial.nc")
