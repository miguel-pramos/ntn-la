"""Figures and best-configuration table from a CSV in results/.

Usage: uv run exp/make_figures.py results/<file>.csv
Reads bler_max from the .meta.json next to the CSV.
"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from exp.analysis import (aggregate, best_configs, breakpoint_delay, config_seeds, load,  # noqa: E402
                          select_and_evaluate)

STYLE = {  # readable in B&W: distinct marker + line
    "genie": dict(marker="o", ls="-", label="ideal (P1)"),
    "olla": dict(marker="s", ls="--", label="re-tuned OLLA (P3)"),
    "fixed": dict(marker="v", ls=(0, (5, 1, 1, 1)), label="delayed CQI − fixed margin"),
    "blind": dict(marker="^", ls=":", label="blind, CQI ignored (P4)"),
    "shrink": dict(marker="D", ls="-.", label="shrinkage, known ρ (P5)"),
}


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

    # one row per CQI error sigma (a single row for ideal-CQI grids), one column per tau_c
    taus = sorted(best["tau_c_ms"].unique(), reverse=True)
    sigmas = sorted(best["sigma_cqi_db"].unique())
    many = len(sigmas) > 1
    fig, axs = plt.subplots(len(sigmas), len(taus), figsize=(3.2 * len(taus), 3 * len(sigmas)),
                            sharey=True, squeeze=False)
    for row, sigma in zip(axs, sigmas):
        for ax, tau in zip(row, taus):
            for pol, style in STYLE.items():
                d = best[(best.sigma_cqi_db == sigma) & (best.tau_c_ms == tau)
                         & (best.policy == pol)].sort_values("delay_ms")
                if d.empty:                                 # policy not in this grid: no legend entry
                    continue
                ax.errorbar(d.delay_ms, d.throughput, yerr=d.throughput_ci, color="k", ms=4,
                            capsize=2, **style)
            title = f"τc = {tau:g} ms" + (f", σ_CQI = {sigma:g} dB" if many else "")
            ax.set(title=title, xlabel="delay (ms)", xscale="symlog", xlim=(0, None))
            ax.set_xscale("symlog", linthresh=10)
            ax.grid(alpha=0.3)
        row[0].set_ylabel("throughput (bit/s/Hz)")
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "throughput_delay.pdf")
    fig.savefig(out / "throughput_delay.png", dpi=150)

    default = agg[(agg.policy == "olla") & (agg.value == 0.1)]
    fig, ax = plt.subplots(figsize=(4, 3))
    for ((sigma, tau), d), mk in zip(default.groupby(["sigma_cqi_db", "tau_c_ms"]), "osD^v<>ph*"):
        d = d.sort_values("delay_ms")
        label = f"τc = {tau:g} ms" + (f", σ_CQI = {sigma:g} dB" if many else "")
        ax.errorbar(d.delay_ms, d.bler, yerr=d.bler_ci, marker=mk, color="k", ms=4,
                    capsize=2, label=label)
    ax.axhline(meta["config"]["fixed"]["target_bler"], color="gray", ls="--", lw=1, label="target")
    ax.set(xlabel="delay (ms)", ylabel="measured BLER", xscale="symlog",
           title="reference OLLA (step_up 0.1 dB)", xlim=(0, None))
    ax.set_xscale("symlog", linthresh=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "bler_delay.pdf")
    fig.savefig(out / "bler_delay.png", dpi=150)
    print(f"written: {out.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
