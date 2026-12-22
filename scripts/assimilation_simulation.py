import glob
import os
import re
import shutil
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import netCDF4 as nc
import numpy as np
import xarray as xr
from bronx.stdtypes.date import Date
from snowtools.tools.update_namelist import update_surfex_namelist_file

from edelassim.visualization.static_files import (
    dem_file,
    forcing_folder,
    get_viirs,
    mask,
    simulation_folder,
    topography_data_folder,
    working_folder,
)


def format_ndatestop(dt: datetime) -> str:
    """Format a datetime object into SURFEX NDATESTOP: YYYY,MM,DD,SECONDS."""
    seconds = dt.hour * 3600 + dt.minute * 60 + dt.second
    return f"{dt.year},{dt.month},{dt.day},{seconds}"


def update_options_nam(
    template_nam: Path,
    out_nam: Path,
    stop_dt: datetime,
    ncols: int = None,
    nrows: int = None,
    x_ll: float = None,
    y_ll: float = None,
    prep_dt: datetime = None,
):
    """Safely update NDATESTOP (and optionally IGN grid / PREP date) in OPTIONS.nam."""
    text = template_nam.read_text()

    # Match all 4 integers of NDATESTOP (YYYY, MM, DD, SECONDS)
    ndatestop_str = f"NDATESTOP={format_ndatestop(stop_dt)},"
    pattern = r"NDATESTOP\s*=\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,?"
    if re.search(pattern, text):
        text = re.sub(pattern, ndatestop_str, text)
    else:
        text = text.replace("&NAM_IO_OFFLINE\n", f"&NAM_IO_OFFLINE\n  {ndatestop_str}\n")

    # Ensure LRESTART=.TRUE. so OFFLINE outputs SURFOUT.nc
    if "LRESTART" in text:
        text = re.sub(r"LRESTART\s*=\s*\.[A-Z]+\.", "LRESTART=.TRUE.", text)
    else:
        text = text.replace("&NAM_IO_OFFLINE\n", "&NAM_IO_OFFLINE\n  LRESTART=.TRUE.,\n")

    # Optionally update IGN domain bounds for PGD
    if all(v is not None for v in [ncols, nrows, x_ll, y_ll]):
        text = re.sub(r"NCOLS\s*=\s*\d+", f"NCOLS={ncols}", text)
        text = re.sub(r"NROWS\s*=\s*\d+", f"NROWS={nrows}", text)
        text = re.sub(r"XX_LLCORNER\s*=\s*[\d\.]+", f"XX_LLCORNER={x_ll}", text)
        text = re.sub(r"XY_LLCORNER\s*=\s*[\d\.]+", f"XY_LLCORNER={y_ll}", text)

    # Optionally update PREP start timestamp
    if prep_dt is not None:
        sec = prep_dt.hour * 3600 + prep_dt.minute * 60 + prep_dt.second
        text = re.sub(r"NYEAR\s*=\s*\d+", f"NYEAR={prep_dt.year}", text)
        text = re.sub(r"NMONTH\s*=\s*\d+", f"NMONTH={prep_dt.month}", text)
        text = re.sub(r"NDAY\s*=\s*\d+", f"NDAY={prep_dt.day}", text)
        text = re.sub(r"XTIME\s*=\s*[\d\.]+", f"XTIME={float(sec)}", text)

    out_nam.write_text(text)


def slice_forcing_bbox(forcing_in: Path, forcing_out: Path, x_min: float, x_max: float, y_min: float, y_max: float):
    """Slice 2D IGN forcing file to bounding box, ensuring ascending y/x order."""
    ds = xr.open_dataset(forcing_in, mask_and_scale=False)
    ds = ds.sortby(["y", "x"]).sel(x=slice(x_min, x_max), y=slice(y_min, y_max))
    forcing_out.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(forcing_out)
    ds.close()


def inject_member_ic_into_prep(template_prep: Path, member_ic_full: Path, out_prep: Path, point_idxs: np.ndarray):
    """
    Copy template PREP.nc (valid geometry & metadata) and overwrite prognostic
    1D spatial fields with sliced values from the member's full-domain IC file.
    """
    out_prep.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(template_prep, out_prep)

    # Metadata/grid variables that must NOT be overwritten
    skip_vars = {
        "DIM_FULL",
        "DIM_NATURE",
        "DIM_SEA",
        "DIM_WATER",
        "DIM_TOWN",
        "NCOLS",
        "NROWS",
        "XX_LLCORNER",
        "XY_LLCORNER",
        "XX",
        "XY",
        "DX",
        "DY",
        "VERSION",
        "BUG",
        "STORAGETYPE",
        "DTCUR-YEAR",
        "DTCUR-MONTH",
        "DTCUR-DAY",
        "DTCUR-TIME",
        "LON",
        "LAT",
    }

    with nc.Dataset(out_prep, "r+") as dst, nc.Dataset(member_ic_full, "r") as src:
        for var_name, dst_var in dst.variables.items():
            if var_name in skip_vars or var_name not in src.variables:
                continue
            if "Number_of_points" in dst_var.dimensions:
                axis = dst_var.dimensions.index("Number_of_points")
                slicer = [slice(None)] * src.variables[var_name].ndim
                slicer[axis] = point_idxs
                dst_var[:] = src.variables[var_name][tuple(slicer)]


def run_surfex_exe(exe_path: Path, work_dir: Path):
    """Execute PGD, PREP, or OFFLINE with OMP_NUM_THREADS=1."""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    try:
        res = subprocess.run(
            [exe_path],
            cwd=work_dir,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return res
    except subprocess.CalledProcessError as e:
        print(f"\n--- {exe_path} FAILED (exit code {e.returncode}) ---")
        if e.stdout:
            print("STDOUT:\n", e.stdout)
        if e.stderr:
            print("STDERR:\n", e.stderr)


def run_assimilation_step(
    prior_prep_files: list[Path], date_str: str, target_mask_bbox: np.ndarray, out_dir: Path
) -> list[Path]:
    """
    -------------------------------------------------------------------------
    [BLANK SPACE FOR ASSIMILATION ALGORITHM]
    Inputs:
      - prior_prep_files: list of PREP_<date>_PF_ENS<mb_id>.nc (length N_ens)
      - date_str: current assimilation date string (e.g., '2021110512')
      - target_mask_bbox: boolean mask on the cropped bounding box
    Must write and return:
      - list of analysis files: out_dir / f"SURFOUT{mb_id}.nc"
    -------------------------------------------------------------------------
    """
    analysis_files = []
    for mb_id, prior_file in enumerate(prior_prep_files):
        ana_file = out_dir / f"SURFOUT{mb_id}.nc"
        # Placeholder: copy prior to posterior without modification
        shutil.copy2(prior_file, ana_file)
        analysis_files.append(ana_file)
    return analysis_files


def main_sequential_assimilation(
    target_mask: xr.DataArray,  # 2D boolean DataArray on full domain (y, x)
    forcing_files: list[Path],  # One full-domain FORCING.nc per member
    prep_files: list[Path],  # One full-domain PREP.nc per member at t_0
    assim_dates: list[Date],  # [t_start, t_assim_1, t_assim_2, ..., t_end]
    sim_dir: Path,
):
    n_members = len(forcing_files)
    sim_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # STEP A: ONCE — Bounding Box Slicing, Point Indices, PGD & Template PREP
    # =========================================================================
    # 1. Compute rectangular bounding box of target_mask (required for IGN grid)
    target_mask_sorted = target_mask.sortby(["y", "x"])

    y_indices = np.where(target_mask_sorted.any(dim="x").values)[0]
    x_indices = np.where(target_mask_sorted.any(dim="y").values)[0]

    y_min_idx, y_max_idx = int(y_indices.min()), int(y_indices.max())
    x_min_idx, x_max_idx = int(x_indices.min()), int(x_indices.max())

    # Slice target_mask using integer indices (+1 because Python slice stop is exclusive)
    # Slice target_mask using integer indices (+1 because Python slice stop is exclusive)
    target_mask_bbox = target_mask_sorted.isel(
        y=slice(y_min_idx, y_max_idx + 1),
        x=slice(x_min_idx, x_max_idx + 1),
    )
    nrows, ncols = target_mask_bbox.shape
    x_min, x_max = float(target_mask_bbox.x.min()), float(target_mask_bbox.x.max())
    y_min, y_max = float(target_mask_bbox.y.min()), float(target_mask_bbox.y.max())

    # Find 1D Number_of_points indices inside the bounding box from member 0's IC
    with nc.Dataset(prep_files[0], "r") as ds0:
        xx_full = ds0.variables["XX"][:]
        xy_full = ds0.variables["XY"][:]
    bbox_cond = (xx_full >= x_min) & (xx_full <= x_max) & (xy_full >= y_min) & (xy_full <= y_max)
    point_idxs = np.where(bbox_cond)[0]

    # np.save(sim_dir / "target_bbox_point_idxs.npy", point_idxs)

    # Slice member 0 forcing & init_TG.nc for PGD/PREP setup
    orig_dir = sim_dir / "grandesrousses250m"
    setup_dir = sim_dir / "setup_pgd_prep"
    setup_dir.mkdir(parents=True, exist_ok=True)

    # xr.open_dataset(forcing_files[0]).sel(x=slice(x_min, x_max), y=slice(y_min, y_max)).to_netcdf(f"{setup_dir}/FORCING.nc")
    # print(
    #     xr.open_dataset(f"{orig_dir}/init_TG.nc")
    #     .sortby(["y", "x"])
    #     .isel(x=slice(x_min_idx, x_max_idx), y=slice(y_min_idx, y_max_idx))
    # )  # .sel(x=slice(x_min, x_max)))
    xr.open_dataset(f"{orig_dir}/init_TG.nc").sortby(["y", "x"]).isel(
        x=slice(x_min_idx, x_max_idx), y=slice(y_min_idx, y_max_idx)
    ).to_netcdf(f"{setup_dir}/init_TG.nc")
    # xr.open_dataset(forcing_files[0]).sortby(["y", "x"]).isel(
    #     x=slice(x_min_idx, x_max_idx), y=slice(y_min_idx, y_max_idx)
    # ).to_netcdf(f"{setup_dir}/FORCING.nc")

    # slice_forcing_bbox(forcing_files[0], setup_dir / "FORCING.nc", x_min, x_max, y_min, y_max)

    # ds_init_tg = xr.open_dataset(f"{sim_dir}/init_TG.nc", mask_and_scale=False).to_ne
    # .isel(x=xidxs, y=idx)
    # ds_tg_sub = (
    #     ds_init_tg.isel(Number_of_points=point_idxs)
    #     if "Number_of_points" in ds_tg.dims
    #     else ds_tg.sortby(["y", "x"]).sel(x=slice(x_min, x_max), y=slice(y_min, y_max))
    # )
    # ds_tg_sub.to_netcdf(setup_dir / "init_TG.nc")
    # ds_tg.close()

    # Symlink static ECOCLIMAP / HWSD files into setup_dir
    # for f in pgd_static_dir.iterdir():
    #     link = setup_dir / f.name
    #     if not link.exists():
    #         link.symlink_to(f)

    # 2. Run PGD and PREP once on the new bounding-box geometry
    print(f"{setup_dir}/OPTIONS.nam")
    # shutil.copy2(f"{orig_dir}/OPTIONS_offline.nam", setup_dir / "OPTIONS.nam")
    # update_surfex_namelist_file(
    #     datebegin=assim_dates[0],
    #     namelistfile=f"{setup_dir}/OPTIONS.nam",
    #     forcing=str(setup_dir / "FORCING.nc"),
    #     dateend=assim_dates[0],
    #     updateloc=True,
    # )
    update_options_nam(
        Path(f"{orig_dir}/OPTIONS_offline.nam"),
        setup_dir / "OPTIONS.nam",
        stop_dt=assim_dates[1],
        ncols=ncols - 1,
        nrows=nrows - 1,
        x_ll=x_min,
        y_ll=y_min,
        prep_dt=assim_dates[0],
    )
    run_surfex_exe("./PGD", setup_dir)
    run_surfex_exe("./PREP", setup_dir)

    master_pgd = setup_dir / "PGD.nc"
    template_prep = setup_dir / "PREP.nc"

    # # =========================================================================
    # # STEP B (Init): Slice Forcings & Create Member Initial Condition Files
    # # =========================================================================
    # t0_str = assim_dates[0].strftime("%Y%m%d%H")
    # current_prep_paths = []

    # for mb_id in range(n_members):
    #     mb_tag = f"mb{mb_id:04d}"
    #     mb_work = sim_dir / "work" / mb_tag
    #     mb_offline_dir = sim_dir / mb_tag / "offline"
    #     mb_work.mkdir(parents=True, exist_ok=True)
    #     mb_offline_dir.mkdir(parents=True, exist_ok=True)

    #     # 3. Slice member forcing into isolated member working folder
    #     slice_forcing_bbox(forcing_files[mb_id], mb_work / "FORCING.nc", x_min, x_max, y_min, y_max)

    #     # Link static PGD.nc into member working folder
    #     pgd_link = mb_work / "PGD.nc"
    #     if not pgd_link.exists():
    #         pgd_link.symlink_to(master_pgd)

    #     # 4. Inject member initial conditions into template PREP.nc
    #     init_prep_path = mb_offline_dir / f"PREP_{t0_str}.nc"
    #     inject_member_ic_into_prep(template_prep, prep_files[mb_id], init_prep_path, point_idxs)
    #     current_prep_paths.append(init_prep_path)

    # # =========================================================================
    # # SEQUENTIAL ASSIMILATION LOOP (Steps b.5 -> c -> d)
    # # =========================================================================
    # for step_idx in range(len(assim_dates) - 1):
    #     t_start = assim_dates[step_idx]
    #     t_next = assim_dates[step_idx + 1]
    #     date_next_str = t_next.strftime("%Y%m%d%H")

    #     pf_dir = sim_dir / "assim" / date_next_str / "prior"
    #     ana_dir = sim_dir / "assim" / date_next_str / "analysis"
    #     pf_dir.mkdir(parents=True, exist_ok=True)
    #     ana_dir.mkdir(parents=True, exist_ok=True)

    #     prior_prep_files = []

    #     # --- Step b.5 & b.6: Forward Model (OFFLINE) for each member ---
    #     for mb_id in range(n_members):
    #         mb_tag = f"mb{mb_id:04d}"
    #         mb_work = sim_dir / "work" / mb_tag

    #         # Symlink active PREP file as PREP.nc in member working folder
    #         prep_link = mb_work / "PREP.nc"
    #         if prep_link.exists() or prep_link.is_symlink():
    #             prep_link.unlink()
    #         prep_link.symlink_to(current_prep_paths[mb_id])

    #         # Update NDATESTOP to next assimilation date

    #         update_options_nam(base_options_nam, mb_work / "OPTIONS.nam", stop_dt=t_next)

    #         # 5. Run OFFLINE until t_next
    #         run_surfex_exe(offline_exe, mb_work)

    #         # 6. Move/rename SURFOUT.nc -> PREP_<date>_PF_ENS<mb_id>.nc
    #         surfout_file = mb_work / "SURFOUT.nc"
    #         prior_file = pf_dir / f"PREP_{date_next_str}_PF_ENS{mb_id}.nc"
    #         shutil.move(str(surfout_file), str(prior_file))
    #         prior_prep_files.append(prior_file)

    #     # --- Step c: Run Assimilation Algorithm ---
    #     # Outputs SURFOUT<mb_id>.nc inside ana_dir
    #     analysis_surfouts = run_assimilation_step(
    #         prior_prep_files=prior_prep_files,
    #         date_str=date_next_str,
    #         target_mask_bbox=target_mask_bbox.values,
    #         out_dir=ana_dir,
    #     )

    #     # --- Step d.7, d.8, d.9: Archive Analysis & Link for Next Window ---
    #     next_prep_paths = []
    #     for mb_id in range(n_members):
    #         mb_tag = f"mb{mb_id:04d}"
    #         mb_soda_dir = sim_dir / mb_tag / "soda"
    #         mb_soda_dir.mkdir(parents=True, exist_ok=True)

    #         # 7. Rename SURFOUT<mb_id>.nc -> mb<mb_id>/soda/PREP_<date>.nc
    #         soda_prep_file = mb_soda_dir / f"PREP_{date_next_str}.nc"
    #         shutil.move(str(analysis_surfouts[mb_id]), str(soda_prep_file))

    #         # 8. Store path so next iteration symlinks it to mb_work/PREP.nc
    #         next_prep_paths.append(soda_prep_file)

    #     current_prep_paths = next_prep_paths


def create_target_mask():
    aoi_bound = 935266, 6439933, 959474, 6445036

    dem_250m = (
        xr.open_dataarray(dem_file).sel(band=1).sel(x=slice(aoi_bound[0], aoi_bound[2]), y=slice(aoi_bound[3], aoi_bound[1]))
    )
    aspect_250m = (
        xr.open_dataarray(f"{topography_data_folder}/250m/ASP_GR_L93_250m.tif")
        .sel(band=1)
        .sel(x=slice(aoi_bound[0], aoi_bound[2]), y=slice(aoi_bound[3], aoi_bound[1]))
    )
    slope_da = (
        xr.open_dataarray(f"{topography_data_folder}/250m/SLP_GR_L93_250m.tif")
        .sel(band=1)
        .sel(x=slice(aoi_bound[0], aoi_bound[2]), y=slice(aoi_bound[3], aoi_bound[1]))
    )

    # Align DEM and aspect onto the exact (y, x) grid of soda_obs
    dem_aligned = dem_250m
    aspect_aligned = aspect_250m

    # Build topographic mask
    alt_mask = (dem_aligned >= 700) & (dem_aligned <= 1500)
    aspect_mask = (aspect_aligned >= 157.5) | (aspect_aligned <= 202.5)
    slope_mask = slope_da > 5
    return alt_mask & aspect_mask & slope_mask


if __name__ == "__main__":
    target_mask = create_target_mask()
    forcing_files = glob.glob(
        "/home/imperatoren/work/edelweiss_assimilation/data/grandesrousses250m/forcing/ALPAGA/mb00*/meteo/*.nc"
    )
    prep_files = glob.glob(
        f"{working_folder}/simulations/edelweiss/reanalysis/assim_viirs_cloudcover055_wy2122_python_secant/mb00*/offline/PREP.GrandesRousses250m_2022011012.nc"
    )
    sim_folder = f"{working_folder}/simulations/edelweiss/reanalysis/local"

    main_sequential_assimilation(
        target_mask=target_mask,
        forcing_files=forcing_files,
        prep_files=prep_files,
        sim_dir=Path(sim_folder),
        assim_dates=[Date(year=2022, month=1, day=10, hour=12), Date(year=2022, month=1, day=11, hour=12)],
    )
