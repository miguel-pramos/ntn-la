"""Aggregation across seeds (mean and 95% Student-t CI) and best-parameter selection."""
import numpy as np
import pandas as pd
from scipy import stats

KEY = ["sigma_cqi_db", "tau_c_ms", "delay_slots", "delay_ms", "policy", "param", "value"]
SCENARIO = ["sigma_cqi_db", "tau_c_ms", "delay_slots", "delay_ms", "policy"]


def with_sigma(df: pd.DataFrame) -> pd.DataFrame:
    """Results from before the CQI error existed have no `sigma_cqi_db` column: they are ideal CQI (0 dB)."""
    if "sigma_cqi_db" in df.columns:
        return df
    return df.assign(sigma_cqi_db=0.0)


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Mean and 95% CI half-width of throughput and BLER per configuration."""
    g = with_sigma(df).groupby(KEY, dropna=False)

    def ci(x):
        n = len(x)
        return stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan

    return g.agg(throughput=("throughput", "mean"), throughput_ci=("throughput", ci),
                 bler=("bler", "mean"), bler_ci=("bler", ci),
                 n_seeds=("seed", "nunique")).reset_index()


def best_configs(agg, bler_max):
    """For each (scenario, policy), the highest-throughput parameter with mean BLER <= bler_max.

    Scenarios with no valid parameter appear with throughput = NaN.
    """
    ok = agg[agg["bler"] <= bler_max]
    idx = ok.groupby(["sigma_cqi_db", "tau_c_ms", "delay_slots", "policy"])["throughput"].idxmax()
    best = ok.loc[idx]
    everything = agg[SCENARIO].drop_duplicates()
    return everything.merge(best, how="left", on=SCENARIO)


def config_seeds(cfg):
    """Seeds of a grid config as (select, evaluate).

    New configs declare disjoint `seeds_select` and `seeds_eval` (rule M1).
    Old configs (prototype) have a single `seeds` list: returns (seeds, seeds),
    i.e. selection and evaluation on the same seeds.
    """
    if "seeds" in cfg:
        if "seeds_select" in cfg or "seeds_eval" in cfg:
            raise ValueError("use either `seeds` or `seeds_select`/`seeds_eval`, not both")
        return list(cfg["seeds"]), list(cfg["seeds"])
    return split_seeds(cfg["seeds_select"], cfg["seeds_eval"])


def split_seeds(seeds_select, seeds_eval):
    """Validate that the selection and evaluation seed sets are non-empty and disjoint."""
    sel, ev = set(seeds_select), set(seeds_eval)
    if not sel or not ev:
        raise ValueError("selection and evaluation seed sets must be non-empty")
    if sel & ev:
        raise ValueError(f"selection and evaluation seeds overlap: {sorted(sel & ev)}")
    return sorted(sel), sorted(ev)


def select_and_evaluate(df, seeds_select, seeds_eval, bler_max):
    """Rule M1: choose the parameter on one seed set, report it on another.

    The choice uses best_configs on `seeds_select`. Throughput and BLER (with CI)
    come only from `seeds_eval`; `throughput_sel` and `bler_sel` keep the
    selection-set values for comparison. Scenarios with no valid parameter in the
    selection set have NaN everywhere. The evaluation BLER is not re-checked
    against bler_max: if it exceeds it, that is the selection optimism showing.
    """
    sel, ev = split_seeds(seeds_select, seeds_eval)
    missing = (set(sel) | set(ev)) - set(df["seed"].unique())
    if missing:
        raise ValueError(f"seeds missing from the data: {sorted(missing)}")
    chosen = best_configs(aggregate(df[df["seed"].isin(sel)]), bler_max)
    chosen = chosen.rename(columns={"throughput": "throughput_sel", "bler": "bler_sel"})
    chosen = chosen[SCENARIO + ["param", "value", "throughput_sel", "bler_sel"]]
    valid = chosen["throughput_sel"].notna()
    evaluated = aggregate(df[df["seed"].isin(ev)])
    out = chosen[valid].merge(evaluated, how="left", on=KEY)
    return pd.concat([out, chosen[~valid]], ignore_index=True).sort_values(SCENARIO, ignore_index=True)


def breakpoint_delay(df, bler_max, policy="olla", n_boot=2000, seed=0):
    """Breakpoint d*: smallest delay at which no parameter of `policy` has mean BLER <= bler_max.

    Per (sigma_cqi_db, tau_c). Point estimate on all seeds in `df` (pass the evaluation seeds),
    95% percentile interval by bootstrap over seeds. The same resampled seeds
    are used for every delay and parameter (a seed is one channel realization).
    The minimum over parameters is taken on the mean BLER, which favors the
    policy: d* tends to come out late, the conservative side for "it breaks".

    Columns: last_valid_ms (largest delay before d* with a valid parameter),
    d_star_ms, ci_low_ms, ci_high_ms (NaN when a bootstrap sample has no
    breakpoint inside the grid, i.e. the upper end is beyond the grid),
    p_found (fraction of bootstrap samples with a breakpoint in the grid),
    valid_after (delays beyond d* that are valid again: noise or non-monotonicity),
    n_seeds.
    """
    rng = np.random.default_rng(seed)
    out = []
    df = with_sigma(df)
    for (sigma, tau), g in df[df["policy"] == policy].groupby(["sigma_cqi_db", "tau_c_ms"]):
        cube = g.pivot_table(index="seed", columns=["delay_ms", "value"], values="bler")
        if cube.isna().any().any():
            raise ValueError(f"sigma_cqi={sigma}, tau_c={tau}: not every (delay, value) has every seed")
        delays = np.array(sorted(cube.columns.get_level_values("delay_ms").unique()))
        cube = cube.reindex(columns=pd.MultiIndex.from_product(
            [delays, sorted(cube.columns.get_level_values("value").unique())]))
        n = len(cube)
        x = cube.to_numpy().reshape(n, len(delays), -1)          # seed x delay x value

        def first_bad(weights):                                  # weights: boot x seed
            best = np.einsum("bs,sdv->bdv", weights, x).min(axis=2) / n   # boot x delay
            bad = best > bler_max
            idx = np.where(bad.any(axis=1), bad.argmax(axis=1), -1)
            return idx, bad

        idx, bad = first_bad(np.ones((1, n)))
        i = idx[0]
        boot_idx, _ = first_bad(rng.multinomial(n, np.full(n, 1 / n), size=n_boot).astype(float))
        boot = np.where(boot_idx >= 0, delays[np.clip(boot_idx, 0, None)], np.inf)  # inf: beyond grid
        found = np.isfinite(boot)
        lo = np.percentile(boot, 2.5, method="lower")
        hi = np.percentile(boot, 97.5, method="higher")
        lo, hi = (v if np.isfinite(v) else np.nan for v in (lo, hi))
        out.append(dict(
            sigma_cqi_db=sigma, tau_c_ms=tau, policy=policy,
            last_valid_ms=delays[i - 1] if i > 0 else np.nan,
            d_star_ms=delays[i] if i >= 0 else np.nan,
            ci_low_ms=lo, ci_high_ms=hi,
            p_found=found.mean(),
            valid_after=int((~bad[0, i + 1:]).sum()) if i >= 0 else 0,
            n_seeds=n))
    return pd.DataFrame(out)

def crossover_delay(best: pd.DataFrame, policy="olla", reference="blind"):
    """Definition C: smallest delay at which `policy` has lower throughput than `reference`.

    `best` is the output of select_and_evaluate (or best_configs).
    """
    out = []
    for (sigma, tau), g in with_sigma(best).groupby(["sigma_cqi_db", "tau_c_ms"]):
        df = g.pivot(index="delay_ms", columns="policy", values="throughput")
        loses = (df[policy] < df[reference]) | df[policy].isna()
        d_star = df.index[loses][0] if len(df.index[loses]) > 0 else np.nan
        out.append({"sigma_cqi_db": sigma, "tau_c_ms": tau, "policy": policy, "d_star_ms": d_star})
    return pd.DataFrame(out)

def load(csv):
    return pd.read_csv(csv)
