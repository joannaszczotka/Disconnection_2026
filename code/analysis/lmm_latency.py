"""
Cortical excitatory peak latency LMM (Table S4 stats).

Per stimulus, fits log(peak_ms) ~ state + (1|subject) + (1|sep) + (1|region)
with state random-intercepts where supported, falling back to simpler
random-effects structure on convergence failure. Computes pairwise contrasts
between Wake / NREM / REM with Holm correction within stimulus.

Note: this analysis is implemented in Python (statsmodels mixedlm) rather
than R for parity with the original analysis used in the manuscript.

Inputs:
    data/processed/df_responders.parquet  (built by build_responder_dataframe.py)

Outputs:
    data/r_stats/latency_cortex/lmm_emmeans.csv
    data/r_stats/latency_cortex/lmm_contrasts.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm


# ─── Paths ──────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
RESP_PATH = REPO_ROOT / "data" / "processed" / "df_responders.parquet"
OUT_DIR = REPO_ROOT / "data" / "r_stats" / "latency_cortex"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EMMEANS_PATH = OUT_DIR / "lmm_emmeans.csv"
CONTRASTS_PATH = OUT_DIR / "lmm_contrasts.csv"


# ─── Constants ──────────────────────────────────────────────────────────────
CORTEX_REGIONS = [
    "VISp", "VISpm", "VISam", "VISa", "VISl", "RSP",
    "MOp", "MOs", "ACA", "SSp", "SSs", "AUD",
]
KEEP_STATES = ["W", "N", "R"]
KEEP_STIMS = ["flash", "click", "puff"]


# ─── Helpers ────────────────────────────────────────────────────────────────
def holm_adjust(p_array):
    p = np.asarray(p_array, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    running = 0.0
    for rank, idx in enumerate(order):
        a = min((n - rank) * p[idx], 1.0)
        running = max(running, a)
        adj[idx] = running
    return adj


def fit_per_stimulus(df, stim):
    """Fit LMM for one stimulus; return dict of estimates or None."""
    sub = df[df["stimulus"] == stim].copy()
    if sub["state"].nunique() < 3 or len(sub) < 30:
        return None

    # Try nested random effects: subject + sep within subject + region
    fit = None
    for vc_spec in (
        {"sep": "0 + C(sep)", "region": "0 + C(region)"},
        {"sep": "0 + C(sep)"},
        None,
    ):
        try:
            kw = dict(
                formula="log_peak_ms ~ C(state, Treatment(reference='W'))",
                data=sub,
                groups=sub["subject"],
                re_formula="~1",
            )
            if vc_spec:
                kw["vc_formula"] = vc_spec
            md = smf.mixedlm(**kw)
            fit = md.fit(reml=True, method="lbfgs", maxiter=300)
            if fit.converged:
                break
            fit = None
        except Exception:
            fit = None

    if fit is None:
        return None

    p = fit.fe_params
    cov = fit.cov_params().loc[p.index, p.index]
    coef_N = next((c for c in p.index if "N]" in c), None)
    coef_R = next((c for c in p.index if "R]" in c), None)
    if coef_N is None or coef_R is None:
        return None

    # Contrasts on log scale (W is reference)
    log_WN = -p[coef_N]
    log_WR = -p[coef_R]
    log_NR = p[coef_N] - p[coef_R]

    se_WN = float(np.sqrt(cov.loc[coef_N, coef_N]))
    se_WR = float(np.sqrt(cov.loc[coef_R, coef_R]))
    var_NR = float(
        cov.loc[coef_N, coef_N] + cov.loc[coef_R, coef_R]
        - 2 * cov.loc[coef_N, coef_R]
    )
    se_NR = float(np.sqrt(max(var_NR, 0)))

    z_WN = log_WN / se_WN
    z_WR = log_WR / se_WR
    z_NR = log_NR / se_NR

    p_WN = 2 * (1 - norm.cdf(abs(z_WN)))
    p_WR = 2 * (1 - norm.cdf(abs(z_WR)))
    p_NR = 2 * (1 - norm.cdf(abs(z_NR)))
    p_holm = holm_adjust([p_WN, p_WR, p_NR])

    # Back-transformed state means (raw medians for descriptive use)
    medians = {st: float(sub.loc[sub["state"] == st, "peak_ms"].median())
               for st in KEEP_STATES}

    # Estimated marginal means: state-specific intercepts on log scale
    intercept = float(p.get("Intercept", 0.0))
    # Treatment(W) coding: W = intercept; N = intercept + coef_N; R = intercept + coef_R
    emm_log = {
        "W": intercept,
        "N": intercept + float(p[coef_N]),
        "R": intercept + float(p[coef_R]),
    }
    emm_se = {
        "W": float(np.sqrt(cov.loc["Intercept", "Intercept"])),
        "N": float(np.sqrt(
            cov.loc["Intercept", "Intercept"] + cov.loc[coef_N, coef_N]
            + 2 * cov.loc["Intercept", coef_N]
        )),
        "R": float(np.sqrt(
            cov.loc["Intercept", "Intercept"] + cov.loc[coef_R, coef_R]
            + 2 * cov.loc["Intercept", coef_R]
        )),
    }

    return {
        "stimulus": stim,
        "n": len(sub),
        "n_subjects": sub["subject"].nunique(),
        "median": medians,
        "emm_log": emm_log,
        "emm_se": emm_se,
        "contrasts": {
            "W - N": {"estimate": log_WN, "se": se_WN,
                      "z": z_WN, "p_raw": p_WN, "p_holm": p_holm[0]},
            "W - R": {"estimate": log_WR, "se": se_WR,
                      "z": z_WR, "p_raw": p_WR, "p_holm": p_holm[1]},
            "N - R": {"estimate": log_NR, "se": se_NR,
                      "z": z_NR, "p_raw": p_NR, "p_holm": p_holm[2]},
        },
    }


# ─── Main ───────────────────────────────────────────────────────────────────
def main():
    print(f"Loading {RESP_PATH.name}...")
    df = pd.read_parquet(RESP_PATH)

    # Filter: cortex + excitatory + valid peak latency
    df = df[df["is_excitatory"].astype(bool)]
    df = df[df["region_group"].isin(CORTEX_REGIONS)]
    df = df[df["state"].isin(KEEP_STATES)]
    df = df[df["stimulus"].isin(KEEP_STIMS)]
    df = df.dropna(subset=["exc_peak_s"]).copy()

    df["peak_ms"] = df["exc_peak_s"] * 1000.0
    df["log_peak_ms"] = np.log(df["peak_ms"])
    df["subject"] = df["subject_expt_probe"].str.extract(r"^(ANPIX\d+-\w+)")[0]
    df = df.rename(columns={"subject_expt_probe": "sep",
                            "region_group": "region"})

    print(f"  {len(df):,} cortical excitatory responders")
    print(f"  Subjects: {df['subject'].nunique()}, "
          f"SEPs: {df['sep'].nunique()}, "
          f"Regions: {df['region'].nunique()}")

    emm_rows = []
    con_rows = []
    for stim in KEEP_STIMS:
        print(f"\nFitting {stim}...")
        res = fit_per_stimulus(df, stim)
        if res is None:
            print(f"  [skip] {stim}: model failed")
            continue

        for st in KEEP_STATES:
            emm_rows.append({
                "stimulus": stim,
                "state": st,
                "emmean": res["emm_log"][st],
                "SE": res["emm_se"][st],
                "median_ms": res["median"][st],
                "n": res["n"],
            })

        for label, c in res["contrasts"].items():
            con_rows.append({
                "stimulus": stim,
                "contrast": label,
                "estimate": c["estimate"],
                "SE": c["se"],
                "z.ratio": c["z"],
                "p.value.raw": c["p_raw"],
                "p.value": c["p_holm"],
                "n": res["n"],
            })

        print(f"  W: {res['median']['W']:.0f} ms, "
              f"N: {res['median']['N']:.0f} ms, "
              f"R: {res['median']['R']:.0f} ms")
        for label, c in res["contrasts"].items():
            sig = ("***" if c["p_holm"] < 0.001
                   else "**" if c["p_holm"] < 0.01
                   else "*" if c["p_holm"] < 0.05
                   else "ns")
            print(f"  {label}: log Δ = {c['estimate']:+.3f}, "
                  f"P (Holm) = {c['p_holm']:.3f} {sig}")

    if not emm_rows:
        raise RuntimeError("No fits succeeded.")

    pd.DataFrame(emm_rows).to_csv(EMMEANS_PATH, index=False)
    pd.DataFrame(con_rows).to_csv(CONTRASTS_PATH, index=False)
    print(f"\nSaved {EMMEANS_PATH}")
    print(f"Saved {CONTRASTS_PATH}")


if __name__ == "__main__":
    main()