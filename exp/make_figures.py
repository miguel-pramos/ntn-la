"""Figures and best-configuration table from a CSV in results/.

Usage: uv run exp/make_figures.py results/<file>.csv
Reads bler_max from the .meta.json next to the CSV.
"""
import json
import pathlib
import sys

import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from exp.analysis import (aggregate, best_configs, breakpoint_delay, config_seeds, load,  # noqa: E402
                          select_and_evaluate)

STYLE = {  # readable in B&W: distinct marker + line
    "genie": dict(marker="o", ls="-", label="ideal (P1)"),
    "olla": dict(marker="s", ls="--", label="re-tuned OLLA (P3)"),
    "fixed": dict(marker="v", ls=(0, (5, 1, 1, 1)), label="delayed CQI $-$ fixed margin"),
    "blind": dict(marker="^", ls=":", label="blind, CQI ignored (P4)"),
    "shrink": dict(marker="D", ls="-.", label=r"shrinkage, known $\rho$ (P5)"),
}


def scenario_label(tau, sigma, show_sigma):
    label = rf"$\tau_c$ = {tau:g} ms"
    return label + (rf", $\sigma_{{\mathrm{{CQI}}}}$ = {sigma:g} dB" if show_sigma else "")


def panels(best, col, ylabel, path, hline=None):
    """`col` of the selected configurations against delay: one row of panels per
    CQI error sigma (a single row for ideal-CQI grids), one column per tau_c."""
    taus = sorted(best["tau_c_ms"].unique(), reverse=True)
    sigmas = sorted(best["sigma_cqi_db"].unique())
    fig, axs = plt.subplots(len(sigmas), len(taus), figsize=(3.2 * len(taus), 3 * len(sigmas)),
                            sharey=True, squeeze=False)
    for row, sigma in zip(axs, sigmas):
        for ax, tau in zip(row, taus):
            for pol, style in STYLE.items():
                d = best[(best.sigma_cqi_db == sigma) & (best.tau_c_ms == tau)
                         & (best.policy == pol)].sort_values("delay_ms")
                if d.empty:                                 # policy not in this grid: no legend entry
                    continue
                ax.errorbar(d.delay_ms, d[col], yerr=d[f"{col}_ci"], color="k", ms=4,
                            capsize=2, **style)
            if hline is not None:
                ax.axhline(hline[0], color="gray", ls="--", lw=1, label=hline[1])
            ax.set(title=scenario_label(tau, sigma, len(sigmas) > 1), xlabel="delay (ms)",
                   xscale="symlog", xlim=(0, None))
            ax.set_xscale("symlog", linthresh=10)
            ax.grid(alpha=0.3)
        row[0].set_ylabel(ylabel)
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=150)


def olla_bler_by_step(agg, path, target, bler_max):
    """Measured OLLA BLER against delay, one curve per step_up: shows how the loop
    breaks earlier the larger the step. Panels per (sigma, tau_c) as in `panels`."""
    olla = agg[agg.policy == "olla"]
    if olla.empty:
        return
    taus = sorted(olla["tau_c_ms"].unique(), reverse=True)
    sigmas = sorted(olla["sigma_cqi_db"].unique())
    steps = sorted(olla["value"].unique())
    shades = plt.cm.Greys(np.linspace(0.45, 1.0, len(steps)))     # darker = larger step
    fig, axs = plt.subplots(len(sigmas), len(taus), figsize=(3.2 * len(taus), 3 * len(sigmas)),
                            sharey=True, squeeze=False)
    for row, sigma in zip(axs, sigmas):
        for ax, tau in zip(row, taus):
            for step, color, mk in zip(steps, shades, "osD^v<>ph*"):
                d = olla[(olla.sigma_cqi_db == sigma) & (olla.tau_c_ms == tau)
                         & (olla.value == step)].sort_values("delay_ms")
                ax.errorbar(d.delay_ms, d.bler, yerr=d.bler_ci, marker=mk, color=color, ms=4,
                            capsize=2, label=f"step_up {step:g} dB")
            ax.axhline(target, color="gray", ls="--", lw=1, label="target")
            ax.axhline(bler_max, color="gray", ls=":", lw=1, label=r"$\mathrm{BLER}_{\max}$")
            ax.set(title=scenario_label(tau, sigma, len(sigmas) > 1), xlabel="delay (ms)",
                   xscale="symlog", xlim=(0, None))
            ax.set_xscale("symlog", linthresh=10)
            ax.grid(alpha=0.3)
        row[0].set_ylabel("measured OLLA BLER")
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=150)


def main():
    csv = pathlib.Path(sys.argv[1])
    meta = json.loads(csv.with_suffix(".meta.json").read_text())
    bler_max = meta["config"]["bler_max"]
    df = load(csv)
    agg = aggregate(df)
    sel, ev = config_seeds(meta["config"])
    if sel == ev:
        print("warning: config has a single `seeds` list; parameter chosen and evaluated "
              "on the same seeds (rule M1 not applied)", file=sys.stderr)
        best = best_configs(agg, bler_max)
    else:
        best = select_and_evaluate(df, sel, ev, bler_max)
    out = ROOT / "figs" / csv.stem
    out.mkdir(parents=True, exist_ok=True)
    best.to_csv(out / "best_configs.csv", index=False)
    if (df.policy == "olla").any():
        breakpoint_delay(df[df.seed.isin(ev)], bler_max).to_csv(out / "breakpoint.csv", index=False)

    target = meta["config"]["fixed"]["target_bler"]
    panels(best, "throughput", "throughput (bit/s/Hz)", out / "throughput_delay")
    # BLER actually reached by each policy's selected parameter (the OLLA sits on the target,
    # the fixed margin anywhere below bler_max)
    panels(best, "bler", "measured BLER", out / "bler_selected_delay",
           hline=(target, "target"))

    olla_bler_by_step(agg, out / "bler_delay", target, bler_max)
    print(f"written: {out.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
