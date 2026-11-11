"""
Fig S4 — Increased and decreased firing rate responses to sensory stimuli.

Panel A: Cortical PSTHs for neurons classified as showing increased,
    decreased, or both increased+decreased firing-rate responses to flashes.
Panel B: Butterfly balance bars — % increased / decreased / both per family
    × state, pooled across stimuli.
Panel C: Heatmap of % increased-FR responders per family × state × stimulus.
Panel D: Fate of Wake responders in NREM sleep (per family). Tracks how each
    increased-FR or decreased-FR Wake responder is classified in NREM.
Panel E: Same as D, but Wake → REM.

Cohort: set by DISCO_COHORT, applied via config.select_cohort in both loaders.
    Every panel is stimulus-evoked, so run this with DISCO_COHORT=standard (28 animals)
    unless you are regenerating the submitted version (published, 24).

Inputs:
  data/processed/psth_cache/cortex/group_<REGION>.parquet
  data/processed/df_responders.parquet

Outputs:
  figures/figS4_exc_inh_responders.png + .pdf
"""
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

# ─── Paths ──────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
import sys as _sys; _sys.path.insert(0, str(REPO_ROOT / "code")); import config as _cfg  # variant-aware paths
PROCESSED_DIR = _cfg.PROCESSED
CORTEX_CACHE = _cfg.PSTH_CACHE / "cortex"
RESPONDERS_PATH = PROCESSED_DIR / "df_responders.parquet"
FIG_DIR = _cfg.FIG_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ─── Style ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 17,
    "axes.labelsize": 20,
    "axes.titlesize": 22,
    "xtick.labelsize": 17,
    "ytick.labelsize": 17,
    "legend.fontsize": 17,
    "figure.dpi": 200,
    "figure.facecolor": "white",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ─── Constants ──────────────────────────────────────────────────────────────
STATES = ["W", "N", "R"]
STIMS = ["flash", "click", "puff"]
STATE_COLORS = {"W": "#2d2d2d", "N": "#3B82F6", "R": "#E04B59"}
STATE_LABELS = {"W": "Wake", "N": "NREM", "R": "REM"}

EXC_COLOR = "#E64B35"
INH_COLOR = "#00A087"
BOTH_COLOR = "#7B61FF"
LOST_COLOR = "#BDBDBD"

CORTEX_REGIONS = ["VISp", "VISpm", "VISam", "VISa", "RSP",
                  "SSp", "SSs", "MOp", "MOs", "ACA", "AUD", "VISl"]

# Region group → family. Matches build_responder_dataframe.py REGION_GROUP_RULES.
# CUN goes to Brainstem (anatomical correction made earlier).
REGION_GROUP_TO_FAMILY = {
    # Cortex
    "VISp": "Cortex", "VISpm": "Cortex", "VISa": "Cortex", "VISam": "Cortex",
    "VISl": "Cortex", "RSP": "Cortex", "MOp": "Cortex", "MOs": "Cortex",
    "ACA": "Cortex", "SSp": "Cortex", "SSs": "Cortex", "AUD": "Cortex",
    # Hippocampus
    "CA1": "Hippocampus", "CA2": "Hippocampus", "CA3": "Hippocampus",
    "DG": "Hippocampus", "SUB": "Hippocampus", "POST": "Hippocampus", "HPF": "Hippocampus",
    # Thalamus
    "LP": "Thalamus", "MD": "Thalamus", "VAL": "Thalamus", "PO": "Thalamus",
    "LG": "Thalamus", "MG": "Thalamus", "VPM": "Thalamus", "VPL": "Thalamus",
    "LD": "Thalamus", "RT": "Thalamus", "VM": "Thalamus", "CL": "Thalamus",
    "CM": "Thalamus", "PF": "Thalamus", "PCN": "Thalamus", "PVT": "Thalamus",
    # Basal Ganglia
    "CP": "Basal Ganglia", "SNr": "Basal Ganglia", "SNc": "Basal Ganglia",
    "LS": "Basal Ganglia", "GP": "Basal Ganglia", "PAL": "Basal Ganglia",
    "SF": "Basal Ganglia",
    # Brainstem (CUN included here, not in cerebellum)
    "MB": "Brainstem", "SC": "Brainstem", "MRN": "Brainstem", "IC": "Brainstem",
    "APN": "Brainstem", "PPT": "Brainstem", "RN": "Brainstem", "RPF": "Brainstem",
    "PAG": "Brainstem", "NOT": "Brainstem", "NPC": "Brainstem", "VTA": "Brainstem",
    "CS": "Brainstem", "PRNc": "Brainstem", "P": "Brainstem", "CUN": "Brainstem",
}

FAMILY_ORDER = ["Cortex", "Thalamus", "Hippocampus", "Basal Ganglia", "Brainstem"]


# ─── Loaders ────────────────────────────────────────────────────────────────
def load_responders():
    """Load df_responders.parquet, attach family + direction columns."""
    if not RESPONDERS_PATH.exists():
        raise FileNotFoundError(
            f"Missing {RESPONDERS_PATH}. "
            "Run code/preprocessing/build_responder_dataframe.py first."
        )
    resp = pd.read_parquet(RESPONDERS_PATH)
    # Cohort is a READ-TIME filter (config.select_cohort / DISCO_COHORT). Without it this
    # figure took df_responders whole, so its n depended on when the file was last rebuilt
    # rather than on a stated choice. Every panel here is stimulus-evoked, so `standard`
    # (28 animals: extended minus the FAST_ISI three) is the set that makes sense;
    # `published` reproduces the submitted version.
    n0 = len(resp)
    resp = _cfg.select_cohort(resp)
    print(f"[cohort] {_cfg.describe().splitlines()[0]}")
    print(f"[cohort] df_responders {n0:,} -> {len(resp):,} rows "
          f"({'%d probes, %d subjects' % _cfg.cohort_counts(resp)})")
    resp = resp[resp["state"].isin(STATES) & resp["stimulus"].isin(STIMS)].copy()
    resp["family"] = resp["region_group"].map(REGION_GROUP_TO_FAMILY)
    resp = resp.dropna(subset=["family"])
    for col in ("is_excitatory", "is_inhibitory"):
        resp[col] = resp[col].astype(bool)

    # Direction classification: exc-only, inh-only, both, or none
    resp["direction"] = "none"
    resp.loc[resp["is_excitatory"] & ~resp["is_inhibitory"], "direction"] = "exc"
    resp.loc[~resp["is_excitatory"] & resp["is_inhibitory"], "direction"] = "inh"
    resp.loc[resp["is_excitatory"] & resp["is_inhibitory"], "direction"] = "both"

    # Unit identifier (stable across state/stim) and per-(state,stim) key
    resp["unit"] = (resp["subject_expt_probe"].astype(str) + "|" +
                    resp["cluster_ids"].astype(str))
    resp["_key"] = (resp["subject_expt_probe"].astype(str) + "|" +
                    resp["cluster_ids"].astype(str) + "|" +
                    resp["state"] + "|" + resp["stimulus"])

    print(f"[responders] {len(resp):,} rows, {resp['unit'].nunique():,} unique units")
    return resp


def load_cortex_psth():
    """Concat cortex psth_cache parquets and build a state×stim×cluster key."""
    parts = []
    if not CORTEX_CACHE.exists():
        raise FileNotFoundError(
            f"Missing {CORTEX_CACHE}. "
            "Run code/preprocessing/build_psth_cache.py first."
        )
    for region in CORTEX_REGIONS:
        pq = CORTEX_CACHE / f"group_{region}.parquet"
        if pq.exists():
            parts.append(pd.read_parquet(pq))
    if not parts:
        raise FileNotFoundError(f"No cortex parquets found in {CORTEX_CACHE}")
    cx = pd.concat(parts, ignore_index=True)
    cx = _cfg.select_cohort(cx)          # same cohort as the responder panels
    cx["state"] = cx["state"].astype(str).str.strip()
    cx["stimulus"] = cx["stimulus"].astype(str).str.strip().str.lower()
    cx = cx[cx["state"].isin(STATES) & cx["stimulus"].isin(STIMS)].copy()

    # Detect schema columns (different parquets may use slightly different names)
    subj_col = "subject_expt_probe"
    clust_col = "cluster_ids" if "cluster_ids" in cx.columns else "cluster_id"

    cx["_key"] = (cx[subj_col].astype(str) + "|" +
                  cx[clust_col].astype(str) + "|" +
                  cx["state"] + "|" + cx["stimulus"])
    print(f"[cortex] {len(cx):,} PSTH rows from {len(parts)} regions")
    return cx, subj_col, clust_col


# ─── Computation ────────────────────────────────────────────────────────────
def compute_mean_psth(cache_df, key_set, subj_col, clust_col, stim="flash"):
    """{state: DataFrame[bin_time, mean, sem, count]} averaged across neurons.

    Per-neuron mean first (collapse over trials), then mean ± SEM across neurons.
    """
    out = {}
    sub = cache_df[(cache_df["stimulus"] == stim) & cache_df["_key"].isin(key_set)]
    if sub.empty:
        return out
    for st in STATES:
        ss = sub[sub["state"] == st]
        if ss.empty:
            continue
        per_neuron = (ss.groupby([subj_col, clust_col, "bin_time"])["fr_hz"]
                        .mean().reset_index())
        agg = (per_neuron.groupby("bin_time")["fr_hz"]
                          .agg(["mean", "sem", "count"]).reset_index()
                          .sort_values("bin_time"))
        out[st] = agg
    return out


def compute_balance(resp):
    """Per family × state, % of responders that are exc-only / inh-only / both.

    Pools across stimuli. Each (cluster, state, stim) responder counts once.
    """
    rows = []
    for fam in FAMILY_ORDER:
        for st in STATES:
            sub = resp[(resp["family"] == fam) & (resp["state"] == st)]
            n_resp = (sub["is_excitatory"] | sub["is_inhibitory"]).sum()
            if n_resp == 0:
                rows.append(dict(family=fam, state=st, pct_exc=np.nan,
                                 pct_inh=np.nan, pct_both=np.nan, n_resp=0))
                continue
            rows.append(dict(
                family=fam, state=st,
                pct_exc=100 * (sub["direction"] == "exc").sum() / n_resp,
                pct_inh=100 * (sub["direction"] == "inh").sum() / n_resp,
                pct_both=100 * (sub["direction"] == "both").sum() / n_resp,
                n_resp=int(n_resp),
            ))
    return pd.DataFrame(rows)


def compute_fate(resp, src_state, tgt_state):
    """Per family: track Wake responders into target state.

    For shared (cluster present in both states) we classify each unit by
    src→tgt direction. For lost (in src not tgt) we record the src direction.
    'both' counts as 'exc' for source (treated as having an excitatory component).
    """
    rows = []
    for fam in FAMILY_ORDER:
        total_src = 0
        fate = {"exc→exc": 0, "exc→inh": 0, "exc→lost": 0,
                "inh→inh": 0, "inh→exc": 0, "inh→lost": 0}

        for stim in STIMS:
            s_src = resp[(resp["family"] == fam) & (resp["state"] == src_state) &
                         (resp["stimulus"] == stim) &
                         (resp["is_excitatory"] | resp["is_inhibitory"])]
            s_tgt = resp[(resp["family"] == fam) & (resp["state"] == tgt_state) &
                         (resp["stimulus"] == stim) &
                         (resp["is_excitatory"] | resp["is_inhibitory"])]
            src_units = set(s_src["unit"])
            tgt_units = set(s_tgt["unit"])
            shared = src_units & tgt_units
            lost = src_units - tgt_units
            if not src_units:
                continue

            src_dir = s_src[s_src["unit"].isin(shared)].set_index("unit")["direction"]
            tgt_dir = s_tgt[s_tgt["unit"].isin(shared)].set_index("unit")["direction"]
            lost_dir = s_src[s_src["unit"].isin(lost)].set_index("unit")["direction"]

            for u in shared:
                sd = src_dir.get(u)
                td = tgt_dir.get(u)
                if sd in ("exc", "both") and td in ("exc", "both"):
                    fate["exc→exc"] += 1
                elif sd in ("exc", "both") and td == "inh":
                    fate["exc→inh"] += 1
                elif sd == "inh" and td == "inh":
                    fate["inh→inh"] += 1
                elif sd == "inh" and td in ("exc", "both"):
                    fate["inh→exc"] += 1

            for u in lost:
                ld = lost_dir.get(u)
                if ld in ("exc", "both"):
                    fate["exc→lost"] += 1
                elif ld == "inh":
                    fate["inh→lost"] += 1

            total_src += len(src_units)

        rows.append(dict(family=fam, total_src=total_src, **fate))
    return pd.DataFrame(rows).set_index("family")


def compute_heatmap_matrix(resp):
    """% increased-FR responders per family (rows) × (state, stim) (cols)."""
    col_order = [(st, stim) for st in STATES for stim in STIMS]
    mat = np.full((len(FAMILY_ORDER), len(col_order)), np.nan)
    n_mat = np.zeros((len(FAMILY_ORDER), len(col_order)), dtype=int)
    for fi, fam in enumerate(FAMILY_ORDER):
        for ci, (st, stim) in enumerate(col_order):
            sub = resp[(resp["family"] == fam) & (resp["state"] == st) &
                       (resp["stimulus"] == stim)]
            n_resp = (sub["is_excitatory"] | sub["is_inhibitory"]).sum()
            if n_resp == 0:
                continue
            mat[fi, ci] = 100 * (sub["direction"] == "exc").sum() / n_resp
            n_mat[fi, ci] = int(n_resp)
    return mat, n_mat, col_order


# ─── Plotting ───────────────────────────────────────────────────────────────
def plot_psth_panels(fig, gs, cx, exc_keys, inh_keys, both_keys,
                     subj_col, clust_col):
    """Row 1 — Three cortex PSTH panels (exc / inh / both) for flash."""
    psth_exc = compute_mean_psth(cx, exc_keys, subj_col, clust_col, stim="flash")
    psth_inh = compute_mean_psth(cx, inh_keys, subj_col, clust_col, stim="flash")
    psth_both = compute_mean_psth(cx, both_keys, subj_col, clust_col, stim="flash")

    panels = [
        (fig.add_subplot(gs[0, 0:4]),  psth_exc,  "Increased firing rates",  EXC_COLOR),
        (fig.add_subplot(gs[0, 5:9]),  psth_inh,  "Decreased firing rates",  INH_COLOR),
        (fig.add_subplot(gs[0, 10:14]), psth_both, "Increased + decreased",   BOTH_COLOR),
    ]
    ax_first, ax_middle = panels[0][0], panels[1][0]

    for pi, (ax, psth, label, color) in enumerate(panels):
        ax.axvline(0, color="k", ls="--", lw=0.8, alpha=0.4, zorder=0)
        ax.axhline(0, color="k", lw=0.6, alpha=0.3, zorder=0)
        n_neurons = None
        for st in STATES:
            if st not in psth:
                continue
            d = psth[st]
            t = d["bin_time"].values
            m = d["mean"].values
            bl = np.mean(m[t < 0]) if (t < 0).any() else 0
            m_bs = m - bl
            s = d["sem"].values
            ax.fill_between(t, m_bs - s, m_bs + s, color=STATE_COLORS[st],
                            alpha=0.12, linewidth=0)
            ax.plot(t, m_bs, color=STATE_COLORS[st], lw=2.5, alpha=0.9,
                    label=STATE_LABELS[st])
            if st == "W" and "count" in d.columns:
                n_neurons = int(d["count"].iloc[0])

        ax.set_xlim(-0.15, 0.4)
        ax.set_xlabel("Time from flash (s)", fontsize=18)
        ylims = ax.get_ylim()
        ax.axvspan(0, 0.25, color=color, alpha=0.04, zorder=0)
        ax.set_ylim(ylims)
        ax.set_title(label, fontweight="bold", color=color, pad=10, fontsize=24)
        ax.grid(axis="y", alpha=0.08)
        ax.tick_params(labelsize=18)
        if n_neurons is not None:
            ax.text(0.97, 0.97, f"n = {n_neurons:,}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=16, color="gray", fontstyle="italic")
        if pi == 0:
            ax.set_ylabel("ΔFR from baseline (Hz)", fontsize=20)

    ax_middle.legend(frameon=True, edgecolor="#DDD", fontsize=18,
                     loc="upper center", bbox_to_anchor=(0.5, 1.30), ncol=3)
    ax_first.text(-0.10, 1.12, "A", transform=ax_first.transAxes,
                  fontsize=28, fontweight="bold", va="top")


def plot_balance(fig, gs, bal):
    """Row 2 — Butterfly bars: % exc vs % inh per family × state."""
    ax = fig.add_subplot(gs[1, 1:13])
    y_pos = 0
    bar_h = 0.36
    state_gap = 0.08
    family_gap = 0.65
    y_labels = []

    for fam in FAMILY_ORDER:
        for si, st in enumerate(STATES):
            row = bal[(bal["family"] == fam) & (bal["state"] == st)]
            if row.empty or row.iloc[0]["n_resp"] == 0:
                y_pos += bar_h + state_gap
                continue
            row = row.iloc[0]
            ax.barh(y_pos, row["pct_exc"], height=bar_h,
                    color=STATE_COLORS[st], alpha=0.85,
                    edgecolor="white", linewidth=0.5)
            if row["pct_both"] > 0:
                ax.barh(y_pos, row["pct_both"], left=row["pct_exc"], height=bar_h,
                        color=STATE_COLORS[st], alpha=0.45,
                        edgecolor="white", linewidth=0.5, hatch="//")
            ax.barh(y_pos, -row["pct_inh"], height=bar_h,
                    color=STATE_COLORS[st], alpha=0.85,
                    edgecolor="white", linewidth=0.5)
            ax.text(max(row["pct_exc"] + row["pct_both"] + 1, 2), y_pos,
                    f"n = {int(row['n_resp']):,}", va="center", ha="left",
                    fontsize=17, fontweight="bold", color="#444")
            if si == 1:
                y_labels.append((y_pos, fam))
            y_pos += bar_h + state_gap
        y_pos += family_gap

    ax.axvline(0, color="black", linewidth=0.8, zorder=0)
    ax.set_xlabel("← % Decreased          % Increased →",
                  fontsize=20, fontweight="bold")
    ax.tick_params(labelsize=18)
    inh_max = bal["pct_inh"].max()
    if not np.isfinite(inh_max):
        inh_max = 5
    for yp, fam in y_labels:
        ax.text(-max(inh_max, 5) - 4, yp, fam.upper(), va="center", ha="right",
                fontsize=19, fontweight="bold", color="black")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", alpha=0.08)
    ax.invert_yaxis()

    handles = [Patch(facecolor=STATE_COLORS[s], alpha=0.85,
                     label=STATE_LABELS[s]) for s in STATES]
    handles.append(Patch(facecolor="gray", alpha=0.45, hatch="//",
                         label="Both incr+decr"))
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01),
              frameon=True, edgecolor="#DDD", fontsize=18, ncol=4)
    ax.text(-0.05, 1.10, "B", transform=ax.transAxes,
            fontsize=28, fontweight="bold", va="top")


def plot_fate_waterfall(ax, fate_df, title, letter):
    """Stacked horizontal bars: Wake-exc and Wake-inh fate per family."""
    fams = [f for f in FAMILY_ORDER if f in fate_df.index]
    y = np.arange(len(fams))
    bar_h = 0.33
    y_exc = y - bar_h / 2 - 0.04
    y_inh = y + bar_h / 2 + 0.04

    for i, fam in enumerate(fams):
        row = fate_df.loc[fam]
        if row["total_src"] == 0:
            continue

        exc_total = row["exc→exc"] + row["exc→inh"] + row["exc→lost"]
        if exc_total > 0:
            vals = [row["exc→exc"] / exc_total * 100,
                    row["exc→inh"] / exc_total * 100,
                    row["exc→lost"] / exc_total * 100]
            left = 0
            for v, c, a in zip(vals, [EXC_COLOR, INH_COLOR, LOST_COLOR],
                                  [0.85, 0.85, 0.5]):
                ax.barh(y_exc[i], v, height=bar_h, left=left, color=c, alpha=a,
                        edgecolor="white", linewidth=0.5)
                left += v
            ax.text(-4, y_exc[i], "incr", va="center", ha="right",
                    fontsize=15, fontweight="bold", color=EXC_COLOR, clip_on=False)
            ax.text(102, y_exc[i], f"n = {int(exc_total):,}",
                    va="center", ha="left", fontsize=17, color="#444")

        inh_total = row["inh→inh"] + row["inh→exc"] + row["inh→lost"]
        if inh_total > 0:
            vals = [row["inh→inh"] / inh_total * 100,
                    row["inh→exc"] / inh_total * 100,
                    row["inh→lost"] / inh_total * 100]
            left = 0
            for v, c in zip(vals, [INH_COLOR, EXC_COLOR, LOST_COLOR]):
                ax.barh(y_inh[i], v, height=bar_h, left=left, color=c, alpha=0.85,
                        edgecolor="white", linewidth=0.5, hatch="///")
                left += v
            ax.text(-4, y_inh[i], "decr", va="center", ha="right",
                    fontsize=15, fontweight="bold", color=INH_COLOR, clip_on=False)
            ax.text(102, y_inh[i], f"n = {int(inh_total):,}",
                    va="center", ha="left", fontsize=17, color="#444")

    ax.set_xlim(0, 140)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("% of Wake neurons", fontsize=19)
    ax.set_yticks(y)
    ax.set_yticklabels([f.upper() for f in fams], fontweight="bold",
                       fontsize=18, color="black")
    ax.tick_params(axis="y", pad=55, labelsize=18)
    ax.tick_params(axis="x", labelsize=17)
    ax.spines["left"].set_visible(False)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.08)
    ax.set_title(title, fontweight="bold", pad=12, fontsize=20)
    ax.text(-0.22, 1.06, letter, transform=ax.transAxes,
            fontsize=28, fontweight="bold", va="top")


def plot_heatmap(fig, gs, mat, n_mat, col_order):
    """Row 3 — % Increased FR heatmap, family × (state, stim)."""
    ax = fig.add_subplot(gs[2, 1:13])
    im = ax.imshow(mat, aspect="auto", vmin=75, vmax=100, cmap="YlOrRd")

    ax.set_xticks(range(len(col_order)))
    ax.set_xticklabels([stim.capitalize() for _, stim in col_order],
                        fontsize=16, fontweight="bold")
    for si, st in enumerate(STATES):
        ax.text(si * 3 + 1, -1.3, STATE_LABELS[st], ha="center", va="bottom",
                fontsize=24, fontweight="bold", color=STATE_COLORS[st])

    ax.set_yticks(range(len(FAMILY_ORDER)))
    ax.set_yticklabels([f.upper() for f in FAMILY_ORDER],
                        fontsize=18, fontweight="bold")
    ax.tick_params(length=0)

    for sep_x in [2.5, 5.5]:
        ax.axvline(sep_x, color="white", linewidth=4)

    for fi in range(mat.shape[0]):
        for ci in range(mat.shape[1]):
            v = mat[fi, ci]
            n = n_mat[fi, ci]
            if np.isfinite(v):
                tc = "white" if v > 93 else "black"
                ax.text(ci, fi - 0.13, f"{v:.0f}%", ha="center", va="center",
                        fontsize=16, fontweight="bold", color=tc)
                ax.text(ci, fi + 0.23, f"({n:,})", ha="center", va="center",
                        fontsize=11, color=tc, alpha=0.7)

    for sp in ax.spines.values():
        sp.set_visible(False)

    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02, aspect=20)
    cb.set_label("% Increased FR", fontsize=18, fontweight="bold")
    cb.ax.tick_params(labelsize=16)
    ax.text(-0.04, 1.18, "C", transform=ax.transAxes,
            fontsize=28, fontweight="bold", va="top")


# ─── Main ───────────────────────────────────────────────────────────────────
def main():
    resp = load_responders()
    cx, subj_col, clust_col = load_cortex_psth()

    # Direction-keyed sets at (state, stim, cluster) granularity
    exc_keys = set(resp[resp["direction"] == "exc"]["_key"])
    inh_keys = set(resp[resp["direction"] == "inh"]["_key"])
    both_keys = set(resp[resp["direction"] == "both"]["_key"])
    print(f"[keys] exc={len(exc_keys):,}  inh={len(inh_keys):,}  "
          f"both={len(both_keys):,}")

    bal = compute_balance(resp)
    fate_NN = compute_fate(resp, "W", "N")
    fate_NR = compute_fate(resp, "W", "R")
    mat, n_mat, col_order = compute_heatmap_matrix(resp)

    # ── Figure ──
    fig = plt.figure(figsize=(28, 32))
    gs = gridspec.GridSpec(4, 14, figure=fig, hspace=0.60, wspace=0.5,
                           left=0.10, right=0.96, top=0.96, bottom=0.03,
                           height_ratios=[0.7, 0.85, 0.65, 1.0])

    plot_psth_panels(fig, gs, cx, exc_keys, inh_keys, both_keys,
                     subj_col, clust_col)
    plot_balance(fig, gs, bal)

    # Row 3: heatmap (C)
    plot_heatmap(fig, gs, mat, n_mat, col_order)

    # Row 4: fate waterfalls (D, E)
    ax_fate_n = fig.add_subplot(gs[3, 0:6])
    ax_fate_r = fig.add_subplot(gs[3, 8:14])
    plot_fate_waterfall(ax_fate_n, fate_NN, "Wake → NREM: neuron fate", "D")
    plot_fate_waterfall(ax_fate_r, fate_NR, "Wake → REM: neuron fate", "E")

    fate_handles = [
        Patch(fc=EXC_COLOR, alpha=0.85, label="→ Increased FR"),
        Patch(fc=INH_COLOR, alpha=0.85, label="→ Decreased FR"),
        Patch(fc=LOST_COLOR, alpha=0.5, label="→ Lost"),
        Patch(fc="white", ec="gray", hatch="///", label="Decr source"),
    ]
    ax_fate_n.legend(handles=fate_handles, loc="lower center",
                     bbox_to_anchor=(1.1, 1.08), frameon=True,
                     edgecolor="#DDD", fontsize=16, ncol=4)

    # Save
    png_path = FIG_DIR / "figS4_exc_inh_responders.png"
    pdf_path = FIG_DIR / "figS4_exc_inh_responders.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"\nSaved: {png_path}")
    print(f"Saved: {pdf_path}")

    plt.show()


if __name__ == "__main__":
    main()