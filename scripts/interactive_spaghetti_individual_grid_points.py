import logging
import os
from datetime import datetime, timedelta
from glob import glob

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.widgets import Button

from edelassim.bdclim import find_station_imshow_location
from edelassim.grids import EdelweissGrandesRoussesGrid
from edelassim.observation_operators import dickinson
from edelassim.postprocess_surfex.soda import (
    alpha_multiple_assimilation,
    alpha_to_grid,
    duplicated_particles_multiple_assimilation,
    duplicated_particles_to_grid,
    estimate_neff_from_duplicated_particles,
)
from edelassim.visualization.spaghetti import spaghetti_plot
from edelassim.visualization.spatial import FSC_CMAP_SNOW_COVER, add_2d_plot
from edelassim.visualization.static_files import (
    dem_file,
    get_data_assimilation_simulation,
    get_duplicated_particles_assim_dates,
    get_viirs,
    list_satellite_clear_dates,
    mask,
    topography_data_folder,
    working_folder,
)
from edelassim.visualization.time_series import plot_ensemble_time_series


# MODIFICA: Uso di button_press_event invece di pick_event per cliccare ovunque su axs[0]
def on_click(event):
    global current_grid_idx
    # Ignora i clic fuori da axs[0] o se si sta usando lo zoom/pan della toolbar
    if event.inaxes != axs[0] or fig.canvas.toolbar.mode != "":
        return

    # Calcola la distanza euclidea tra il punto cliccato e tutti i pixel nella griglia imshow
    distances = np.hypot(imshow_locations[:, 0] - event.xdata, imshow_locations[:, 1] - event.ydata)
    current_grid_idx = int(np.argmin(distances))
    update_spaghetti_plot()


def last_good_date(good_dates_list: list[datetime]):
    global current_date
    for d in reversed(good_dates_list):
        if d < current_date:
            current_date = d
            break
    update_spaghetti_plot()


def next_good_date(good_dates_list: list[datetime]):
    global current_date
    for d in good_dates_list:
        if d > current_date:
            current_date = d
            break
    update_spaghetti_plot()


def update_spaghetti_plot():
    [ax.clear() for ax in axs]
    xg, yg = x_coords[current_grid_idx], y_coords[current_grid_idx]
    print("X", xg, "Y", yg)
    add_2d_plot(
        soda_obs.data_vars["SCF"].sel(time=current_date),
        axs[0],
        dem_250m,
        "VIIRS FSC [-]",
        cmap=FSC_CMAP_SNOW_COVER,
        vmin=0,
        vmax=1,
    )
    if not mean_of_locations:
        # Yellow point selected location,
        sel_x, sel_y = imshow_locations[current_grid_idx]
        axs[0].plot(
            sel_x,
            sel_y,
            marker="o",
            markersize=8,
            color="gold",
            markeredgecolor="black",
            linewidth=0,
        )
    # all selected locations
    axs[0].plot(
        target_imshow_locations[:, 0],
        target_imshow_locations[:, 1],
        marker=".",
        markersize=4,
        color="cyan",
        alpha=0.8,
        linewidth=0,
    )

    if mean_of_locations:
        edel_openloop_spaghetti = edelweiss_open_loop.where(target_mask).mean(dim=("x", "y"))
        edel_simulations_spaghetti = [sim.where(target_mask).mean(dim=("x", "y")) for sim in edelweiss_simulations]
        fsc_spaghetti = soda_obs.data_vars["SCF"].where(target_mask).mean(dim=("x", "y"))
        unertainties_spaghetti = [unc.where(target_mask).mean(dim=("x", "y")) for unc in uncertainties]
    else:
        edel_openloop_spaghetti = edelweiss_open_loop.sel(x=xg, y=yg, method="nearest")
        edel_simulations_spaghetti = [sim.sel(x=xg, y=yg, method="nearest") for sim in edelweiss_simulations]
        fsc_spaghetti = soda_obs.data_vars["SCF"].sel(x=xg, y=yg, method="nearest")
        unertainties_spaghetti = [unc.sel(x=xg, y=yg, method="nearest") for unc in uncertainties]

    spaghetti_plot(
        edelweiss_openloop=edel_openloop_spaghetti,
        edelweiss_simulations=edel_simulations_spaghetti,
        fsc=fsc_spaghetti,
        plot_colors=plot_colors,
        plot_labels=plot_labels,
        uncertainties=unertainties_spaghetti,
        ax_sd=axs[1],
        ax_fsc=axs[2],
    )

    axs[1].vlines(current_date, 0, 2, color="black", linewidth=2)
    axs[2].vlines(current_date, 0, 1, color="black", linewidth=2)

    fig.canvas.draw_idle()


logger = logging.getLogger("logger")
logging.basicConfig(level=logging.INFO)

if __name__ == "__main__":
    period_start, period_end = datetime(year=2022, month=1, day=10, hour=12), datetime(year=2022, month=1, day=25, hour=12)
    period = slice(period_start, period_end)
    aoi_bound = 935266, 6439933, 959474, 6445036
    area_bbox = ()
    xpids = [
        # "assim_viirs_cloudcover055_wy2122_soda_dev",
        "assim_viirs_cloudcover055_wy2122_python_pf",
        # "assim_viirs_cloudcover055_wy2122_python_secant",
        "assim_viirs_cloudcover055_wy2122_sigma_obs_var",
        # "assim_viirs_cloudcover055_wy2122_sigma_var_no_infl"
    ]
    plot_colors = ["darkgreen", "brown"]
    plot_labels = ["Python discrete sigma obs const", "Python sigma obs var"]
    observation_folder = f"{working_folder}/observations/grandesrousses250m/"
    mean_of_locations = False

    logger.info("Reading data")
    edelweiss_open_loop = get_data_assimilation_simulation("open_loop", period=period).data_vars["DSN_T_ISBA"]
    good_dates_viirs, _ = list_satellite_clear_dates(period=period)

    files = glob(f"{observation_folder}/meteofrance/soda/assim_viirs_sigma_obs_variable/*.nc")
    t_coord = [datetime.strptime(os.path.basename(f)[-13:-3], "%Y%m%d%H") for f in files]
    soda_obs = (
        xr.open_mfdataset(files, combine="nested", concat_dim="time")
        .assign_coords({"time": t_coord})
        .sel(time=period)
        .rename_dims({"xx": "x", "yy": "y"})
        .rename_vars({"xx": "x", "yy": "y"})
        .sortby("y", ascending=False)
        .sel(
            x=slice(aoi_bound[0], aoi_bound[2]),
            y=slice(aoi_bound[3], aoi_bound[1]),
        )
    )

    uncertainties = []
    edelweiss_simulations = []
    for xpid in xpids:
        print(xpid)
        if "var" in xpid:
            uncertainty = soda_obs.data_vars["UNC"]
        else:
            uncertainty = 0.15 * xr.ones_like(soda_obs.data_vars["UNC"])
        if "no_infl" in xpid:
            alpha = xr.ones_like(soda_obs.data_vars["UNC"])
        else:
            alpha_files = glob(f"{working_folder}/simulations/edelweiss/reanalysis/{xpid}/soda/*ALPHA*")
            alpha = (
                alpha_to_grid(alpha_multiple_assimilation(alpha_files), EdelweissGrandesRoussesGrid())
                .sel(time=period)
                .reindex_like(uncertainty, fill_value=1.0)
            )

        uncertainty = uncertainty / np.sqrt(alpha)
        uncertainties.append(uncertainty)
        edelweiss_simulations.append(get_data_assimilation_simulation(xpid, period=period).data_vars["DSN_T_ISBA"])

    dem_250m = (
        xr.open_dataarray(dem_file).sel(band=1).sel(x=slice(aoi_bound[0], aoi_bound[2]), y=slice(aoi_bound[3], aoi_bound[1]))
    )

    fig, axs = plt.subplots(nrows=3, figsize=(18, 12))

    aspect_250m = (
        xr.open_dataarray(f"{topography_data_folder}/250m/ASP_GR_L93_250m.tif")
        .sel(band=1)
        .sel(x=slice(aoi_bound[0], aoi_bound[2]), y=slice(aoi_bound[3], aoi_bound[1]))
    )
    # Align DEM and aspect onto the exact (y, x) grid of soda_obs
    ref_grid = soda_obs.data_vars["SCF"].isel(time=0)
    dem_aligned = dem_250m.where(1 - mask).reindex_like(ref_grid, method="nearest")
    aspect_aligned = aspect_250m.where(1 - mask).reindex_like(ref_grid, method="nearest")

    # Build topographic mask: elevation 700-1500m and North aspect (337.5° to 22.5°)
    alt_mask = (dem_aligned >= 700) & (dem_aligned <= 1500)
    north_mask = (aspect_aligned >= 157.5) | (aspect_aligned <= 202.5)
    target_mask = alt_mask & north_mask
    target_mask_flat = target_mask.values.flatten()

    # All grid points the user can interact with
    x_coords, y_coords = np.meshgrid(soda_obs.x.values, soda_obs.y.values)
    x_coords, y_coords = x_coords.flatten(), y_coords.flatten()
    imshow_locations = np.array(
        [find_station_imshow_location(x, y, soda_obs["x"], soda_obs["y"]) for x, y in zip(x_coords, y_coords)]
    )
    target_imshow_locations = imshow_locations[target_mask_flat]

    current_grid_idx = 0

    # MODIFICA: Connessione dell'evento clic una sola volta
    fig.canvas.mpl_connect("button_press_event", on_click)

    button_width = 0.05
    button_height = 0.07
    button_y1 = 0.8
    button_x1 = 0

    current_date = period_start
    ax_d_minus = fig.add_axes([button_x1 + button_width, button_y1, button_width, button_height])
    ax_d_plus = fig.add_axes([button_x1 + 2 * button_width, button_y1, button_width, button_height])
    btn_d_minus = Button(ax_d_minus, "D-")
    btn_d_plus = Button(ax_d_plus, "D+")
    btn_d_minus.on_clicked(lambda e: last_good_date(good_dates_viirs))
    btn_d_plus.on_clicked(lambda e: next_good_date(good_dates_viirs))

    # MODIFICA: Chiamata iniziale per disegnare subito i grafici all'apertura
    update_spaghetti_plot()

    plt.show()
