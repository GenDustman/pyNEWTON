import argparse
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MultipleLocator
import numpy as np
import uproot


THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import dataLoaderUtils
import utils


def configure_thesis_style():
    mpl.rcParams.update(
        {
            "figure.figsize": (8.0, 5.6),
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
            "legend.frameon": False,
            "legend.fontsize": 12,
        }
    )


def load_sampled_neutrino_energies(file_path: str) -> np.ndarray:
    with uproot.open(file_path) as root_file:
        energies = root_file["eventTree"]["Enu"].array(library="np")
    return energies[np.isfinite(energies)]


def trap_integral(y_values: np.ndarray, x_values: np.ndarray) -> float:
    return float(np.sum(0.5 * (y_values[1:] + y_values[:-1]) * (x_values[1:] - x_values[:-1])))


def build_theory_curves(repo_root: Path):
    energies_interp = np.arange(0.0, 54.0, 0.01)

    total_xs_path = repo_root / "data" / "total_xs" / "Haxton1987_NEWTON.csv"
    energies_raw, xs_raw = dataLoaderUtils.loadCrossSectionCSV(str(total_xs_path), threshold=utils.threshold)

    with np.errstate(divide="ignore", invalid="ignore"):
        log_xs_raw = np.log10(xs_raw)

    log_xs_interp = np.interp(
        energies_interp,
        energies_raw,
        log_xs_raw,
        left=-np.inf,
        right=log_xs_raw[-1],
    )
    xs_interp = np.power(10.0, log_xs_interp)

    mudar_flux = 96.0 * np.power(energies_interp, 2) * np.power(utils.mass_mu_MeV, -4) * (utils.mass_mu_MeV - 2.0 * energies_interp)
    mudar_flux = np.where(mudar_flux > 0.0, mudar_flux, 0.0)
    folded = xs_interp * mudar_flux

    mudar_flux_pdf = mudar_flux / trap_integral(mudar_flux, energies_interp)
    folded_pdf = folded / trap_integral(folded, energies_interp)
    return energies_interp, mudar_flux_pdf, folded_pdf


def main():
    parser = argparse.ArgumentParser(description="Plot the pyNEWTON MuDAR neutrino energy distribution.")
    parser.add_argument("input_file", help="Path to a pyNEWTON ROOT file containing eventTree")
    parser.add_argument("output_plot", help="Path to the output plot, e.g. PNG or PDF")
    parser.add_argument("--bins", type=int, default=140, help="Number of bins for the sampled Enu histogram")
    parser.add_argument("--dpi", type=int, default=320, help="Output resolution for raster formats")
    parser.add_argument("--title", default="", help="Optional title")
    parser.add_argument("--sampled-only", action="store_true", help="Plot only the sampled Enu histogram without theory overlays")
    args = parser.parse_args()

    configure_thesis_style()

    sampled_energies = load_sampled_neutrino_energies(args.input_file)
    output_path = Path(args.output_plot)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(constrained_layout=True)

    ax.hist(
        sampled_energies,
        bins=args.bins,
        range=(0.0, 54.0),
        density=True,
        histtype="step",
        linewidth=2.0,
        color="black",
        label="Sampled events in ROOT output",
    )

    if not args.sampled_only:
        energies_interp, mudar_flux_pdf, folded_pdf = build_theory_curves(REPO_ROOT)
        ax.plot(energies_interp, mudar_flux_pdf, linewidth=2.0, color="C0", linestyle="--", label=r"MuDAR source $\nu_e$ spectrum")
        ax.plot(energies_interp, folded_pdf, linewidth=2.2, color="C1", label=r"pyNEWTON sampling PDF after $\sigma(E_\nu)$ folding")
        ax.legend(loc="upper left")

    ax.set_xlabel(r"Neutrino energy, $E_\nu$ [MeV]")
    ax.set_ylabel(r"Normalized density [MeV$^{-1}$]")
    ax.set_xlim(0.0, 54.0)
    ax.xaxis.set_major_locator(MultipleLocator(5.0))
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())

    if args.title:
        ax.set_title(args.title, pad=10)

    fig.savefig(output_path, dpi=args.dpi)
    plt.close(fig)

    print(f"Saved plot to {output_path}")
    print(f"Events plotted: {len(sampled_energies)}")
    print("Sampled Enu corresponds to the cross-section-folded pyNEWTON interaction spectrum.")


if __name__ == "__main__":
    main()