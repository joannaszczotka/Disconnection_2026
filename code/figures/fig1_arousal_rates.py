"""
Figure 1: Arousal rates by sleep state across stimulus modalities.

Tests whether stimulus-evoked arousal differs between NREM and REM sleep
across flash, click, and puff stimuli. Uses GEE logistic regression with
animal as the clustering variable (binomial family, exchangeable working
correlation, robust sandwich SEs) and Benjamini-Hochberg FDR correction
across all reported tests.

OR convention: OR > 1 indicates higher arousal odds in the FIRST category
relative to the second.

Inputs (relative to repo root):
    data/processed/df_trials.parquet
        Built by code/preprocessing/build_trial_dataframe.py
        Columns: animal, session, state {N,IS,R}, arousal {Y,N}, stimulus

Outputs:
    figures/fig1_arousal_rates.{png,pdf}
    tables/table_s1_arousal_gee.{csv,docx}
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

# ─── Paths ────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "data" / "processed" / "df_trials.parquet"
FIG_DIR = REPO_ROOT / "figures"
TAB_DIR = REPO_ROOT / "tables"

# ─── Constants ────────────────────────────────────────────────────────────
# Restrict analyses to these three stimulus modalities; movie and USV
# trials in the source data are excluded throughout (matches paper Methods).
STIMULI = ["flash", "click", "puff"]

CONDS = ["flash", "click", "puff", "all"]
STATE_ORDER = ["N", "R"]
STATE_LABELS = {"N": "NREM", "R": "REM"}
STIM_LABELS = {"flash": "Flash", "click": "Click", "puff": "Puff"}

# Pairs are (first, second) — OR > 1 means first has higher arousal odds
STATE_PAIR_A = ("N", "R")
STIM_PAIRS_B = [("click", "flash"), ("puff", "flash"), ("puff", "click")]

PALETTE = {"N": "#3B82F6", "R": "#E04B59"}


# ─── GEE ──────────────────────────────────────────────────────────────────
def fit_gee_contrast(sub, factor, pair, categories):
    """Fit GEE with pair[1] as reference; return contrast for pair[0].

    OR returned = odds(first) / odds(second).
    """
    first, second = pair
    sub = sub.copy()
    sub["arousal_binary"] = (sub["arousal"] == "Y").astype(int)
    sub[factor] = pd.Categorical(sub[factor], categories=categories)
    try:
        fit = smf.gee(
            f"arousal_binary ~ C({factor}, Treatment('{second}'))",
            groups="animal",
            data=sub,
            family=sm.families.Binomial(),
            cov_struct=sm.cov_struct.Exchangeable(),
        ).fit()
    except Exception as e:
        print(f"  ⚠ GEE failed for {factor}={pair}: {e}")
        return None

    res = pd.DataFrame({
        "coef": fit.params,
        "se": fit.bse,
        "z": fit.tvalues,
        "pval": fit.pvalues,
    })
    res["OR"] = np.exp(res["coef"])
    res["OR_ci_low"] = np.exp(res["coef"] - 1.96 * res["se"])
    res["OR_ci_high"] = np.exp(res["coef"] + 1.96 * res["se"])

    matches = [i for i in res.index if f"[T.{first}]" in str(i)]
    if not matches:
        return None
    r = res.loc[matches[0]]
    return {
        "OR": r["OR"],
        "ci": (r["OR_ci_low"], r["OR_ci_high"]),
        "z": r["z"],
        "pval": r["pval"],
    }


# ─── Summaries ────────────────────────────────────────────────────────────
def summarize_by_animal(sub_df, animals, states):
    """Per-animal arousal rate by state, plus pooled mean."""
    grp = (
        sub_df.groupby(["animal", "state"])
        .agg(
            total_trials=("state", "size"),
            arousal_trials=("arousal", lambda x: (x == "Y").sum()),
        )
        .reset_index()
    )
    idx = pd.MultiIndex.from_product([animals, states], names=["animal", "state"])
    grp = grp.set_index(["animal", "state"]).reindex(idx, fill_value=0).reset_index()
    grp["percent_arousal"] = np.where(
        grp["total_trials"] > 0,
        100.0 * grp["arousal_trials"] / grp["total_trials"],
        np.nan,
    )
    avg = grp.groupby("state")[["total_trials", "arousal_trials"]].sum().reset_index()
    avg["percent_arousal"] = np.where(
        avg["total_trials"] > 0,
        100.0 * avg["arousal_trials"] / avg["total_trials"],
        0.0,
    )
    return avg, grp


def build_stats_table(df_nr, df_trials):
    """Run all GEE contrasts (panels A and B) and apply BH-FDR across them."""
    rows = []

    # Panel A: NREM vs REM within each stimulus
    s1, s2 = STATE_PAIR_A
    for cond in CONDS:
        sub = df_nr if cond == "all" else df_nr[df_nr["stimulus"] == cond]
        d = fit_gee_contrast(sub, "state", STATE_PAIR_A, STATE_ORDER) or {}
        ci = d.get("ci", (np.nan, np.nan))
        rows.append({
            "panel": "A",
            "comparison": f"{STATE_LABELS[s1]} vs. {STATE_LABELS[s2]}",
            "within": cond.capitalize(),
            "OR": d.get("OR", np.nan),
            "ci_low": ci[0],
            "ci_high": ci[1],
            "z": d.get("z", np.nan),
            "pval": d.get("pval", np.nan),
        })

    # Panel B: stimulus contrasts within each state
    for state in STATE_ORDER:
        sub_state = df_trials[df_trials["state"] == state]
        for pair in STIM_PAIRS_B:
            d = fit_gee_contrast(
                sub_state, "stimulus", pair, ["flash", "click", "puff"]
            ) or {}
            ci = d.get("ci", (np.nan, np.nan))
            rows.append({
                "panel": "B",
                "comparison": f"{STIM_LABELS[pair[0]]} vs. {STIM_LABELS[pair[1]]}",
                "within": STATE_LABELS[state],
                "OR": d.get("OR", np.nan),
                "ci_low": ci[0],
                "ci_high": ci[1],
                "z": d.get("z", np.nan),
                "pval": d.get("pval", np.nan),
            })

    table = pd.DataFrame(rows)
    mask = table["pval"].notna()
    _, padj, _, _ = multipletests(
        table.loc[mask, "pval"].values, method="fdr_bh", alpha=0.05
    )
    table["pval_bh"] = np.nan
    table.loc[mask, "pval_bh"] = padj
    return table


# ─── Display formatting ───────────────────────────────────────────────────
def fmt_p(p):
    if pd.isna(p):
        return "—"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def display_table(table):
    return pd.DataFrame({
        "Comparison": table["comparison"],
        "Within": table["within"],
        "OR": table["OR"].apply(lambda v: "—" if pd.isna(v) else f"{v:.2f}"),
        "95% CI": table.apply(
            lambda r: "—" if pd.isna(r["ci_low"])
            else f"{r['ci_low']:.2f}–{r['ci_high']:.2f}",
            axis=1,
        ),
        "z": table["z"].apply(lambda v: "—" if pd.isna(v) else f"{v:.2f}"),
        "P": table["pval"].apply(fmt_p),
        "P (BH-FDR)": table["pval_bh"].apply(fmt_p),
    })


# ─── Output: CSV + DOCX ───────────────────────────────────────────────────
def save_csv(disp, table, out_path):
    out = disp.copy()
    out.insert(0, "Panel", table["panel"].values)
    out.to_csv(out_path, index=False)
    print(f"✓ CSV saved: {out_path}")


def save_docx(panel_A, panel_B, n_all, n_puff, n_tests, out_path):
    """Science-style DOCX: horizontal rules only, italic P/z."""
    try:
        from docx import Document
        from docx.enum.table import WD_TABLE_ALIGNMENT
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
        from docx.shared import Pt
    except ImportError:
        print("⚠ python-docx not installed — DOCX not saved.")
        return

    THIN = {"val": "single", "sz": "4", "color": "000000"}
    NONE = {"val": "nil"}

    def set_cell_border(cell, **kwargs):
        tc = cell._tc
        tcPr = tc.get_or_add_tcPr()
        tcBorders = OxmlElement("w:tcBorders")
        for edge, val in kwargs.items():
            el = OxmlElement(f"w:{edge}")
            el.set(qn("w:val"), val.get("val", "single"))
            el.set(qn("w:sz"), val.get("sz", "4"))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), val.get("color", "000000"))
            tcBorders.append(el)
        tcPr.append(tcBorders)

    def write_header_cell(cell, text):
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        italic_lead = None
        if text == "z":
            italic_lead = "z"
        elif text == "P" or text.startswith("P ("):
            italic_lead = "P"
        if italic_lead is not None:
            r1 = p.add_run(italic_lead)
            r1.bold = True
            r1.italic = True
            r1.font.size = Pt(9)
            rest = text[len(italic_lead):]
            if rest:
                r2 = p.add_run(rest)
                r2.bold = True
                r2.font.size = Pt(9)
        else:
            r = p.add_run(text)
            r.bold = True
            r.font.size = Pt(9)

    def write_panel(doc, header, df_panel):
        h = doc.add_paragraph()
        hr = h.add_run(header)
        hr.bold = True
        hr.italic = True
        hr.font.size = Pt(9)
        h.paragraph_format.space_before = Pt(6)
        h.paragraph_format.space_after = Pt(2)

        ncols = len(df_panel.columns)
        nrows = len(df_panel) + 1
        t = doc.add_table(rows=nrows, cols=ncols)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER

        for j, col in enumerate(df_panel.columns):
            write_header_cell(t.rows[0].cells[j], col)

        for i, (_, rd) in enumerate(df_panel.iterrows()):
            for j, col in enumerate(df_panel.columns):
                c = t.rows[i + 1].cells[j]
                c.text = str(rd[col])
                for p in c.paragraphs:
                    for r in p.runs:
                        r.font.size = Pt(9)
                    p.alignment = (
                        WD_ALIGN_PARAGRAPH.LEFT
                        if col in ("Comparison", "Within")
                        else WD_ALIGN_PARAGRAPH.CENTER
                    )

        for i, row in enumerate(t.rows):
            for c in row.cells:
                set_cell_border(
                    c,
                    left=NONE,
                    right=NONE,
                    top=THIN if i <= 1 else NONE,
                    bottom=THIN if (i == 0 or i == nrows - 1) else NONE,
                )

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Arial"
    style.font.size = Pt(9)

    title_p = doc.add_paragraph()
    tr = title_p.add_run("Table S1. ")
    tr.bold = True
    tr.font.size = Pt(10)
    title_p.add_run(
        "Pairwise comparisons of stimulus-evoked arousal rates across sleep "
        "states and stimulus modalities (GEE logistic regression, BH-FDR "
        "corrected)."
    ).font.size = Pt(10)
    title_p.paragraph_format.space_after = Pt(6)

    write_panel(doc, "A. Between sleep states (within each stimulus)", panel_A)
    write_panel(doc, "B. Between stimuli (within each state)", panel_B)

    fn = doc.add_paragraph()
    fn.paragraph_format.space_before = Pt(6)
    r = fn.add_run(
        "GEE logistic regression with binomial family and exchangeable working "
        "correlation structure; robust (sandwich) standard errors. Clustering "
        f"variable: animal (n = {n_all} for flash and click; n = {n_puff} for "
        "puff). OR, odds ratio for arousal in the first category relative to "
        "the second (OR > 1 indicates higher arousal odds in the first). "
        "CI, confidence interval. P (BH-FDR), Benjamini–Hochberg FDR-corrected "
        f"P across all {n_tests} tests reported in the table. 'All' pooled "
        "across flash, click, and puff trials. Analyses restricted to flash, "
        "click, and puff trials; other stimulus types (movie, ultrasonic "
        "vocalization) were excluded."
    )
    r.font.size = Pt(8)
    r.italic = True

    doc.save(out_path)
    print(f"✓ DOCX saved: {out_path}")


# ─── Plot ─────────────────────────────────────────────────────────────────
def pval_to_stars(p):
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def add_bracket(ax, x1, x2, y, p, h=2.5, fontsize=20, show_ns=False):
    s = pval_to_stars(p)
    if not s or (s == "ns" and not show_ns):
        return
    ax.plot(
        [x1, x1, x2, x2],
        [y, y + h, y + h, y],
        color="black",
        lw=1.3,
        clip_on=False,
    )
    ax.text(
        (x1 + x2) / 2,
        y + h + 0.5,
        s,
        ha="center",
        va="bottom",
        fontsize=fontsize,
        fontweight="bold",
        clip_on=False,
    )


def make_figure(
    avg_all,
    dots_all,
    state_bh_by_key,
    title="",
    show_ns=False,
):
    BG = "white"
    DOT_ALPHA, DOT_SIZE, PCT_FSIZE = 0.85, 50, 22

    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.sans-serif": ["DejaVu Sans"],
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "font.size": 22,
        "axes.titlesize": 28,
        "axes.labelsize": 28,
        "xtick.labelsize": 28,
        "ytick.labelsize": 24,
    })
    np.random.seed(0)

    fig, ax = plt.subplots(figsize=(14, 11))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    x = np.arange(len(CONDS))
    w = 0.24
    offsets = {"N": -w / 2.0, "R": +w / 2.0}
    ax.set_xlim(-0.7, len(CONDS) - 0.3)
    ax.set_ylim(0, 145)
    ax.grid(False)

    trial_map = {}
    for i, cond in enumerate(CONDS):
        for st in STATE_ORDER:
            x0 = x[i] + offsets[st]
            row = avg_all[(avg_all["cond"] == cond) & (avg_all["state"] == st)]
            if len(row) == 0:
                pct, a, t = 0.0, 0, 0
            else:
                pct = float(row["percent_arousal"].iloc[0])
                a = int(row["arousal_trials"].iloc[0])
                t = int(row["total_trials"].iloc[0])
            trial_map[(cond, st)] = (a, t, pct)

            ax.bar(
                x0,
                pct,
                width=w * 0.92,
                facecolor="none",
                edgecolor=PALETTE[st],
                linewidth=3.2,
                zorder=6,
            )

            dsub = dots_all[
                (dots_all["cond"] == cond) & (dots_all["state"] == st)
            ].copy()
            dsub = dsub[np.isfinite(dsub["percent_arousal"])]
            if len(dsub) > 0:
                jitter = (np.random.rand(len(dsub)) - 0.5) * (w * 0.42)
                ax.scatter(
                    np.full(len(dsub), x0) + jitter,
                    dsub["percent_arousal"].values,
                    s=DOT_SIZE,
                    color=PALETTE[st],
                    alpha=DOT_ALPHA,
                    edgecolors="white",
                    linewidths=0.6,
                    zorder=4,
                )

            ax.text(
                x0,
                pct + 2,
                f"{pct:.1f}%",
                ha="center",
                va="bottom",
                fontsize=PCT_FSIZE,
                fontweight=700,
                color="black",
                zorder=10,
            )

    # Significance brackets (BH-corrected p-values)
    for i, cond in enumerate(CONDS):
        heights = [trial_map.get((cond, st), (0, 0, 0))[2] for st in STATE_ORDER]
        max_h = max(heights) if heights else 0
        d = state_bh_by_key.get(("N", "R", cond), {})
        p_bh = d.get("pval_bh", np.nan)
        if not show_ns and (pd.isna(p_bh) or p_bh >= 0.05):
            continue
        x1 = x[i] + offsets["N"]
        x2 = x[i] + offsets["R"]
        add_bracket(ax, x1, x2, max_h + 12, p_bh)

    # Axes
    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in CONDS])
    ax.tick_params(axis="x", pad=12, length=0)
    ax.set_ylabel("Arousal rate (%)", labelpad=14)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0", "25", "50", "75", "100"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_linewidth(1.2)
    ax.tick_params(axis="y", length=6, width=1.2)
    if title:
        ax.set_title(title, pad=14, fontweight=700)

    fig.tight_layout()

    # Legend — inside the axes, top-right corner where there's empty space
    state_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=16,
            markerfacecolor=PALETTE[s],
            markeredgecolor="white",
            markeredgewidth=0.9,
        )
        for s in STATE_ORDER
    ]
    ax.legend(
        state_handles,
        [STATE_LABELS[s] for s in STATE_ORDER],
        title="Arousal from state",
        loc="upper right",
        frameon=False,
        fontsize=22,
        title_fontsize=24,
        labelspacing=0.6,
    )

    return fig


# ─── Main ─────────────────────────────────────────────────────────────────
def main(save=True, show=True):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    # Load
    df_trials = pd.read_parquet(DATA_PATH)
    # Restrict to the three reported stimulus modalities (excludes movie, USV).
    # This matches the paper Methods and ensures the "All" pooled comparison
    # is across flash/click/puff only.
    df_trials = df_trials[df_trials["stimulus"].isin(STIMULI)].copy()
    df_nr = df_trials[df_trials["state"].isin(STATE_ORDER)].copy()
    animals = sorted(df_trials["animal"].unique())
    n_all = len(animals)
    n_puff = df_trials[df_trials["stimulus"] == "puff"]["animal"].nunique()

    # Per-animal summaries for plotting
    avg_rows, dot_rows = [], []
    for cond in CONDS:
        sub = df_nr if cond == "all" else df_nr[df_nr["stimulus"] == cond]
        a, d = summarize_by_animal(sub, animals, STATE_ORDER)
        a["cond"] = cond
        d["cond"] = cond
        avg_rows.append(a)
        dot_rows.append(d)
    avg_all = pd.concat(avg_rows, ignore_index=True)
    dots_all = pd.concat(dot_rows, ignore_index=True)

    # Stats (with BH-FDR)
    table = build_stats_table(df_nr, df_trials)
    n_tests = int(table["pval"].notna().sum())
    n_survive = int((table["pval_bh"] < 0.05).sum())

    # Lookup for plotting
    state_bh_by_key = {}
    for cond in CONDS:
        m = (table["panel"] == "A") & (table["within"] == cond.capitalize())
        if m.any():
            state_bh_by_key[("N", "R", cond)] = table.loc[m].iloc[0].to_dict()

    # Display
    disp = display_table(table)
    panel_A = disp.loc[table["panel"] == "A"].reset_index(drop=True)
    panel_B = disp.loc[table["panel"] == "B"].reset_index(drop=True)
    print("=" * 100)
    print("TABLE S1 — Pairwise comparisons of stimulus-evoked arousal rates")
    print(f"BH-FDR across {n_tests} tests; {n_survive} survive q=0.05.")
    print(
        "OR convention: first category vs. second "
        "(OR > 1 → first has more arousals)."
    )
    print("=" * 100)
    print("\nPanel A — Between sleep states (within each stimulus):")
    print(panel_A.to_string(index=False))
    print("\nPanel B — Between stimuli (within each state):")
    print(panel_B.to_string(index=False))

    # Save tables
    if save:
        save_csv(disp, table, TAB_DIR / "table_s1_arousal_gee.csv")
        save_docx(
            panel_A,
            panel_B,
            n_all,
            n_puff,
            n_tests,
            TAB_DIR / "table_s1_arousal_gee.docx",
        )

    # Figure
    fig = make_figure(
        avg_all,
        dots_all,
        state_bh_by_key,
        title="Arousal rates: NREM vs. REM (GEE, BH-FDR)",
    )
    if save:
        fig.savefig(
            FIG_DIR / "fig1_arousal_rates.png", dpi=300, bbox_inches="tight"
        )
        fig.savefig(FIG_DIR / "fig1_arousal_rates.pdf", bbox_inches="tight")
        print(
            f"✓ Figure saved: {FIG_DIR / 'fig1_arousal_rates.png'} (+ .pdf)"
        )
    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, table


if __name__ == "__main__":
    main()