import numpy as np
import xarray as xr
from mountain_data_binner.mountain_binner import MountainBinner, MountainBinnerConfig


def create_indexed_bin_data_array(data: xr.DataArray, bins: np.ndarray):
    bins_array = np.digitize(data.values, bins=bins)
    return xr.DataArray(data=bins_array, coords=data.coords)


def compute_sigma_obs(
    rmse_mapping: xr.DataArray,
    mountain_binner_config: MountainBinnerConfig,
    fsc_observation: xr.DataArray | None = None,
    sza_observation: xr.DataArray | None = None,
) -> xr.DataArray:

    iselection_dict = {}
    if mountain_binner_config.slope_map_path is not None:
        slope = xr.open_dataarray(mountain_binner_config.slope_map_path).sel(band=1).drop_vars("band")
        slope_bins = MountainBinner.default_slope_bands().bins[:-1]
        iselection_dict.update(slope_bins=create_indexed_bin_data_array(slope, slope_bins) - 1)

    if mountain_binner_config.aspect_map_path is not None:
        aspect = MountainBinner.aspect_map_transform(
            xr.open_dataarray(mountain_binner_config.aspect_map_path).sel(band=1).drop_vars("band")
        )
        aspect_bins = MountainBinner.regular_8_aspect_bins().bins[:-1]
        iselection_dict.update(aspect=create_indexed_bin_data_array(aspect, aspect_bins) - 1)

    if mountain_binner_config.forest_mask_path is not None:
        landcover = (
            xr.open_dataset(mountain_binner_config.forest_mask_path)
            .sel(band=1)
            .drop_vars("band")
            .data_vars["__xarray_dataarray_variable__"]
        )
        landcover_bins = MountainBinner.forest_mask_bins().bins[:-1]
        iselection_dict.update(landcover=create_indexed_bin_data_array(landcover, landcover_bins) - 1)

    if fsc_observation is not None:
        fsc_bins_array = np.digitize(fsc_observation.values, bins=np.array([0, 1, *np.arange(26, 100, 25), 100, 101][:-1]))
        iselection_dict.update(ref_fsc_bins=xr.DataArray(data=fsc_bins_array, coords=fsc_observation.coords) - 1)

    if sza_observation is not None:
        sza_bins_array = np.digitize(sza_observation.values, bins=np.array([*np.arange(0, 90, 15), 255])[:-1])
        iselection_dict.update(sensor_zenith_bins=xr.DataArray(data=sza_bins_array, coords=sza_observation.coords) - 1)

    mapped_uncertainty = rmse_mapping.isel(iselection_dict)
    mapped_uncertainty = mapped_uncertainty.drop_vars(iselection_dict.keys())

    return mapped_uncertainty
