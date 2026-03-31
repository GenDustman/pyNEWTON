import argparse
from pathlib import Path

import awkward as ak
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, SymLogNorm
from matplotlib.ticker import AutoMinorLocator, MultipleLocator
import numpy as np
import uproot


PLOT_CONFIG = {
    "input_file": "/raid1/genli/G4d2o_simulations/pynewton_prod_mudar_10x100k/pynewton_prod_mudar_100k_000.root",
    "output_plot": "/home/genli/pyNEWTON/checks/plots/electron_ke_vs_theta_mudar_100000_thesis.png",
    "energy": "kinetic",
    "xbins": 180,
    "ybins": 180,
    "dpi": 320,
    "cmap": "viridis",
    "log_scale": False,
    "title": "",
}


def load_electron_data(file_path: str):
    with uproot.open(file_path) as root_file:
        event_tree = root_file["eventTree"]
        arrays = event_tree.arrays(["theta_deg", "outParticlePDG", "outParticleKE", "outParticleMass"], library="ak")

    is_electron = arrays["outParticlePDG"] == 11
    electron_ke = ak.firsts(arrays["outParticleKE"][is_electron])
    electron_mass = ak.firsts(arrays["outParticleMass"][is_electron])

    theta_deg = ak.to_numpy(arrays["theta_deg"])
    electron_ke = ak.to_numpy(ak.fill_none(electron_ke, np.nan))
    electron_total = electron_ke + ak.to_numpy(ak.fill_none(electron_mass, np.nan))

    valid = np.isfinite(theta_deg) & np.isfinite(electron_ke)
    return theta_deg[valid], electron_ke[valid], electron_total[valid]


def configure_thesis_style():
    mpl.rcParams.update(
        {
            "figure.figsize": (8.0, 6.2),
            "figure.dpi": 140,
            "savefig.dpi": 320,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#222222",
            "axes.linewidth": 1.15,
            "axes.labelsize": 17,
            "axes.titlesize": 18,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.size": 6,
            "ytick.major.size": 6,
            "xtick.minor.size": 3,
            "ytick.minor.size": 3,
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
        }
    )


def choose_norm(histogram: np.ndarray, use_log_scale: bool):
    if not use_log_scale:
        return Normalize(vmin=0.0, vmax=float(np.max(histogram)))

    max_count = float(np.max(histogram))
    if max_count <= 0.0:
        return Normalize(vmin=0.0, vmax=1.0)

    # Keep zero on the color scale while using log-like spacing above 1 count.
    return SymLogNorm(linthresh=1.0, linscale=1.0, vmin=0.0, vmax=max_count, base=10)


def main():
    # Edit PLOT_CONFIG above for the default workflow. Command-line args remain optional.
    parser = argparse.ArgumentParser(description="Plot pyNEWTON electron energy versus neutrino angle.")
    parser.add_argument(
        "input_file",
        nargs="?",
        default=PLOT_CONFIG["input_file"],
        help="Path to a pyNEWTON ROOT file containing eventTree",
    )
    parser.add_argument(
        "output_plot",
        nargs="?",
        default=PLOT_CONFIG["output_plot"],
        help="Path to the output plot, e.g. PNG or PDF",
    )
    parser.add_argument(
        "--energy",
        choices=["kinetic", "total"],
        default=PLOT_CONFIG["energy"],
        help="Electron energy definition for the x-axis",
    )
    parser.add_argument("--xbins", type=int, default=PLOT_CONFIG["xbins"], help="Number of x-axis bins")
    parser.add_argument("--ybins", type=int, default=PLOT_CONFIG["ybins"], help="Number of y-axis bins")
    parser.add_argument("--dpi", type=int, default=PLOT_CONFIG["dpi"], help="Output resolution for raster formats")
    parser.add_argument("--cmap", default=PLOT_CONFIG["cmap"], help="Matplotlib colormap to use")
    scale_group = parser.add_mutually_exclusive_group()
    scale_group.add_argument("--log-scale", dest="log_scale", action="store_true", help="Use log-like color scaling")
    scale_group.add_argument("--linear-color", dest="log_scale", action="store_false", help="Use a linear color scale instead of logarithmic")
    parser.set_defaults(log_scale=PLOT_CONFIG["log_scale"])
    parser.add_argument("--title", default=PLOT_CONFIG["title"], help="Optional title; leave empty for thesis-ready output without a title")
    args = parser.parse_args()

    if args.input_file == "/path/to/input.root" or args.output_plot == "/path/to/output.png":
        raise SystemExit("Set PLOT_CONFIG['input_file'] and PLOT_CONFIG['output_plot'] in the script, or pass them on the command line.")

    configure_thesis_style()

    theta_deg, electron_ke, electron_total = load_electron_data(args.input_file)
    energy = electron_ke if args.energy == "kinetic" else electron_total
    x_label = r"Electron kinetic energy, $T_e$ [MeV]" if args.energy == "kinetic" else r"Electron total energy, $E_e$ [MeV]"

    output_path = Path(args.output_plot)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    x_max = max(1.0, np.nanmax(energy) * 1.01)
    histogram, x_edges, y_edges = np.histogram2d(
        energy,
        theta_deg,
        bins=[args.xbins, args.ybins],
        range=[[0.0, x_max], [0.0, 180.0]],
    )

    fig, ax = plt.subplots(constrained_layout=True)
    mesh = ax.pcolormesh(
        x_edges,
        y_edges,
        histogram.T,
        shading="auto",
        cmap=args.cmap,
        norm=choose_norm(histogram, use_log_scale=args.log_scale),
        rasterized=True,
    )

    colorbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    colorbar.set_label("Events per bin", labelpad=10)

    ax.set_xlabel(x_label)
    ax.set_ylabel(r"Electron scattering angle, $\theta_\nu$ [deg]")
    ax.set_xlim(0.0, x_max)
    ax.set_ylim(0.0, 180.0)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_major_locator(MultipleLocator(20.0))
    ax.yaxis.set_minor_locator(MultipleLocator(10.0))

    if args.title:
        ax.set_title(args.title, pad=10)

    fig.savefig(output_path, dpi=args.dpi)
    plt.close(fig)

    print(f"Saved plot to {output_path}")
    print(f"Events plotted: {len(theta_deg)}")
    print(f"X-axis choice: {args.energy}")
    print(f"Color scale: {'log-like' if args.log_scale else 'linear'}")


if __name__ == "__main__":
    main()