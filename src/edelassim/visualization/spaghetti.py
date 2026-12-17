import numpy as np
import xarray as xr
from matplotlib.axes import Axes

from edelassim.observation_operators import dickinson
from edelassim.visualization.time_series import plot_ensemble_time_series


def spaghetti_plot(
    edelweiss_openloop: xr.DataArray,
    ax_sd: Axes,
    ax_fsc: Axes,
    fsc,
    edelweiss_simulations: list[xr.DataArray],
    plot_colors: list[str],
    plot_labels: list[str],
    uncertainties: list[xr.DataArray] | None = None,
):

    plot_ensemble_time_series(
        edelweiss_openloop,
        mb_to_plot=-1,
        ax=ax_sd,
        color="blue",
        label="open_loop",
    )
    plot_ensemble_time_series(
        dickinson(edelweiss_openloop),
        mb_to_plot=-1,
        ax=ax_fsc,
        color="blue",
        label="open loop",
    )
    ax_fsc.plot(
        fsc.time,
        fsc,
        marker="o",
        markersize=5,
        color="red",
        linewidth=0,
        label="VIIRS",
    )

    for i, (edelweiss, uncertainty) in enumerate(zip(edelweiss_simulations, uncertainties)):
        plot_ensemble_time_series(
            edelweiss,
            mb_to_plot=-1,
            ax=ax_sd,
            color=plot_colors[i],
            label=plot_labels[i],
        )
        # MODIFICA: Corretti colore ed etichetta per le simulazioni assimilate in axs[2]
        plot_ensemble_time_series(
            dickinson(edelweiss),
            mb_to_plot=-1,
            ax=ax_fsc,
            color=plot_colors[i],
            label=plot_labels[i],
        )

        if uncertainties:
            ax_fsc.errorbar(
                fsc.time.values + np.timedelta64(i * 7200 * 1000000000),
                fsc,
                yerr=uncertainty,
                capsize=2,
                linewidth=1,
                color=plot_colors[i],
                fmt="none",
            )
    ax_sd.legend()
    ax_sd.grid(True)
    ax_sd.set_title("SD")
    ax_sd.set_ylabel("[m]")

    ax_fsc.legend()
    ax_fsc.grid(True)
    ax_fsc.set_ylim(0, 1)
    ax_fsc.set_title("FSC")
    ax_fsc.set_ylabel("[-]")
