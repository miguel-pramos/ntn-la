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
    "blind": dict(marker="^", ls=":", label="fixed margin (P4)"),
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

    taus = sorted(best["tau_c_ms"].unique(), reverse=True)
    fig, axs = plt.subplots(1, len(taus), figsize=(3.2 * len(taus), 3), sharey=True)
    for ax, tau in zip(axs, taus):
        for pol, style in STYLE.items():
            d = best[(best.tau_c_ms == tau) & (best.policy == pol)].sort_values("delay_ms")
            ax.errorbar(d.delay_ms, d.throughput, yerr=d.throughput_ci, color="k", ms=4, capsize=2, **style)
        ax.set(title=f"τc = {tau:g} ms", xlabel="delay (ms)", xscale="symlog", xlim=(0, None))
        ax.set_xscale("symlog", linthresh=10)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("throughput (bit/s/Hz)")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "throughput_delay.pdf")
    fig.savefig(out / "throughput_delay.png", dpi=150)

    default = agg[(agg.policy == "olla") & (agg.value == 0.1)]
    fig, ax = plt.subplots(figsize=(4, 3))
    for (tau, d), mk in zip(default.groupby("tau_c_ms"), "osD^v"):
        d = d.sort_values("delay_ms")
        ax.errorbar(d.delay_ms, d.bler, yerr=d.bler_ci, marker=mk, color="k", ms=4,
                    capsize=2, label=f"τc = {tau:g} ms")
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
