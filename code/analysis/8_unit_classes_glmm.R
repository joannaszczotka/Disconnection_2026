# 8_unit_classes_glmm.R
#
# Per-neuron binomial GLMM for population-class membership.
# Replaces the per-probe Gaussian LMM as the primary analysis for Fig 4 /
# Table S8. Uses a 0-1 binomial GLMM with response per neuron instead of a
# LMM using fractions.
#
# ── 2026-06 revision: state random-slope guard on the contrast SE ───────────
# The previous version fit intercept-only random structures
#   ... ~ state + (1|neuron_uid) + (1|subject) + (1|session) + (1|sep) + (1|region)
# which leaves the state-contrast SE reflecting the (fixed-at-1) binomial
# sampling variance rather than how much the state effect varies across units
# and animals. On ~250k-500k binomial rows this deflates the SE and inflates
# the contrast z (z ~ 80-110 in the prior Table S8a), i.e. the test is
# overpowered by pseudoreplication and "p < 0.001" carries little information.
#
# Fix (this version): carry a by-unit random SLOPE for state, matching the
# structure already used and validated in Table S4A:
#     ... ~ state + (1|neuron_uid) + (1|subject) + (1 + state | sep_stim)
# where sep_stim = probe x stimulus. The slope makes the contrast SE reflect
# between-unit variability in the state effect rather than total trial count.
# The neuron intercept still ties each neuron's W/N/R observations together.
#
# The slope is tried in three progressively simpler forms (correlated ->
# uncorrelated -> slope-on-subject) before the ladder falls back to the old
# intercept-only structures, so behaviour degrades gracefully and the
# convergence audit records, per fit, whether a slope was actually retained.
#
# Diagnostics added:
#   - Pearson overdispersion ratio (sum(pearson_resid^2)/df.residual) is
#     computed for every retained fit and logged. Ratio >> 1 means residual
#     extra-binomial variance remains; if a slope fit still shows a high ratio,
#     an observation-level random effect (1|obs_id) is the next lever (noted
#     in the warning, not fit by default — it is heavy and often won't
#     co-converge with the slope).
#   - FIT_INTERCEPT_BASELINE (default TRUE) additionally fits the OLD
#     intercept-only FULL_RE model for each (class x threshold) state-only
#     analysis and writes a before/after table of z and SE next to the slope
#     model. Set FALSE for the final production run once the comparison is
#     banked.
#
# Aggregation:
#   The per-neuron-per-trial classifications from the upstream classifier are
#   collapsed to (neuron x state x stimulus x threshold) counts:
#     n_active_trials = number of trials this neuron was active in this
#                       state x stimulus condition
#     n_persister     = number of those trials classified as persister
#     n_newcomer / n_early_only / n_ongoer  (analogously)
#
#   Binomial GLMM per class and per threshold:
#     cbind(n_<class>, n_active_trials - n_<class>) ~ state + <random effects>
#
# Pairwise W/N/R contrasts via emmeans (Benjamini-Hochberg FDR within class).
# State x stimulus interaction model fit for the bs1sd primary threshold only.
# Both bs1sd (primary) and p95 (robustness) thresholds are run.
#
# Inputs:  data/r_stats/popclass/popclass_neuron_data.csv
# Outputs: data/r_stats/popclass/  (same folder as before) but every new file
#          carries the OUT_SUFFIX ("_slope") so it sits beside the previous
#          run's CSVs WITHOUT overwriting them:
#            popclass_glmm_contrasts_slope.csv         (W-N, W-R, N-R per class)
#            popclass_glmm_emmeans_slope.csv           (probabilities per state per class)
#            popclass_glmm_by_stim_slope.csv           (state contrasts within each stim)
#            popclass_glmm_anova_<class>_slope.csv     (Type III interaction tests)
#            popclass_glmm_convergence_slope.csv       (re_used + slope flag + dispersion)
#            popclass_glmm_baseline_vs_slope_slope.csv (old intercept-only z/SE vs new)
#          Re-runs don't clobber the suffixed files either: if one already
#          exists and OVERWRITE_OUTPUTS is FALSE, a timestamped copy is written.
#
# Usage from repo root:
#   Rscript code/analysis/8_unit_classes_glmm.R
#
# Expected runtime: longer than the intercept-only version because each retained
# fit is now a random-slope model and the ladder may try several rungs. Budget
# ~3-6 h with FIT_INTERCEPT_BASELINE = TRUE, ~2-4 h without. Run overnight.

suppressPackageStartupMessages({
  library(lme4)
  library(lmerTest)
  library(emmeans)
  library(dplyr)
  library(car)
})

# ── Paths ──────────────────────────────────────────────────────────────────
get_script_dir <- function() {
  a <- commandArgs(trailingOnly = FALSE)
  m <- grep("^--file=", a, value = TRUE)
  if (length(m)) dirname(normalizePath(sub("^--file=", "", m[1]))) else getwd()
}
SCRIPT_DIR <- get_script_dir()
REPO_ROOT  <- normalizePath(file.path(SCRIPT_DIR, "..", ".."))

source(file.path(REPO_ROOT, "code", "config.R")); .dp <- disco_paths(REPO_ROOT)  # variant-aware paths
.dc <- disco_cohort(REPO_ROOT)
POPCLASS_DIR <- file.path(.dp$R_STATS, "popclass")
INPUT_PATH   <- file.path(POPCLASS_DIR, "popclass_neuron_data.csv")
OUTPUT_DIR   <- POPCLASS_DIR
dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)

# popclass_neuron_data.csv is built from the 31-animal SUPERSET and carries the
# FAST_ISI animals' relabelled stimuli. Cohort and stimulus are filtered at read
# time INDEPENDENTLY, as in 9_cosinesimilarity_lmm.R / 10_subcx_cos_lmm.R /
# 11_OFF_class_BH_slope_lmm.R: the cohort filter is the stated choice, the
# stimulus guard keeps fast_isi_click / omission out even under
# DISCO_COHORT=extended. This script received the cohort half of the 2026-11-17
# fix but not this half, so ANPIX58-Waxey's train (149,866 rows) and omission
# (15,904 rows) cells entered EVERY model below -- including the primary
# state-only fit, not just the state x stimulus one, because both read the same
# `dthr`. omission trials deliver no stimulus at all, so a trial there cannot
# carry an onset-referenced response class.
STIMS <- c("flash", "click", "puff")

# New outputs get this suffix so they sit alongside the previous run's CSVs
# (popclass_glmm_*.csv) without overwriting them. e.g.
#   popclass_glmm_contrasts_slope.csv  (new)  vs  popclass_glmm_contrasts.csv (old)
OUT_SUFFIX <- "_slope"

# Belt-and-suspenders: even with the suffix, never silently clobber on a
# re-run. If a suffixed target already exists and OVERWRITE_OUTPUTS is FALSE,
# a timestamped copy is written instead.
OVERWRITE_OUTPUTS <- FALSE

# ── Constants ──────────────────────────────────────────────────────────────
CLASSES <- list(
  persister  = "n_persister",
  newcomer   = "n_newcomer",
  early_only = "n_early_only",
  ongoer     = "n_ongoer"
)
THRESHOLDS <- c("bs1sd", "p95")  # bs1sd primary, p95 robustness

# Toggle the old-model before/after comparison (adds one intercept-only fit
# per class x threshold on the state-only analysis). Turn off for production.
FIT_INTERCEPT_BASELINE <- TRUE

# Overdispersion ratio above which we warn that an OLRE may be warranted.
OVERDISP_WARN <- 1.5

# Random-effects ladder. Slope-bearing structures (the fix) are tried first;
# the original intercept-only structures remain as the fallback floor so the
# script never does worse than before. The richest CONVERGING structure is
# kept, and whether it carries a state slope is recorded in the audit.
#   sep_stim = probe (sep) x stimulus, the S3A "probe_stim" unit.
SLOPE_RE <- c(
  "(1 | neuron_uid) + (1 | subject) + (1 + state | sep_stim)",   # primary (S3A-style)
  "(1 | neuron_uid) + (1 | subject) + (1 + state || sep_stim)",  # uncorrelated slope
  "(1 | neuron_uid) + (1 | subject) + (1 + state || subject)"    # slope at animal level
)
INTERCEPT_RE <- c(
  "(1 | neuron_uid) + (1 | subject) + (1 | session) + (1 | sep) + (1 | region)",  # old FULL_RE
  "(1 | neuron_uid) + (1 | subject) + (1 | sep) + (1 | region)",
  "(1 | neuron_uid) + (1 | subject)",
  "(1 | neuron_uid)"
)
RE_LADDER  <- c(SLOPE_RE, INTERCEPT_RE)
# The old primary structure, used as the explicit before/after baseline.
BASELINE_RE <- INTERCEPT_RE[1]

CTRL <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))

# ── Helpers ────────────────────────────────────────────────────────────────
fmt_p <- function(p) ifelse(p < 0.001, "< 0.001", sprintf("%.3f", p))
fmt_star <- function(p) {
  ifelse(p < 0.001, "***",
    ifelse(p < 0.01, "**",
      ifelse(p < 0.05, "*", "n.s.")))
}

# TRUE if a random-effects formula carries a state slope (vs intercept-only).
has_state_slope <- function(re_str) grepl("state", re_str, fixed = TRUE)

# Write a CSV without ever silently overwriting. If the target exists and
# OVERWRITE_OUTPUTS is FALSE, a timestamped sibling is written instead.
# Returns the path actually written.
safe_write_csv <- function(df, path) {
  if (file.exists(path) && !OVERWRITE_OUTPUTS) {
    ts  <- format(Sys.time(), "%Y%m%d_%H%M%S")
    alt <- sub("\\.csv$", paste0("__", ts, ".csv"), path)
    cat(sprintf("  EXISTS, not overwriting %s -> writing %s\n",
                basename(path), basename(alt)))
    path <- alt
  }
  write.csv(df, path, row.names = FALSE)
  path
}

# Bolker-style Pearson overdispersion ratio for a binomial GLMM. Meaningful
# here because the response is binomial counts (n_active_trials > 1), not
# Bernoulli. Ratio ~ 1 is clean; >> 1 means residual extra-binomial variance.
overdisp_ratio <- function(m) {
  rdf <- df.residual(m)
  if (is.na(rdf) || rdf <= 0) return(NA_real_)
  rp <- residuals(m, type = "pearson")
  sum(rp^2) / rdf
}

# Fit a single fixed structure (no ladder) — used for the baseline model.
fit_glmm_one <- function(outcome_lhs, fixed_rhs, re_str, data, label = "") {
  f <- as.formula(sprintf("%s ~ %s + %s", outcome_lhs, fixed_rhs, re_str))
  t0 <- Sys.time()
  m <- tryCatch(
    suppressMessages(suppressWarnings(
      glmer(f, data = data, family = binomial, control = CTRL)
    )),
    error = function(e) {
      cat(sprintf("  [%s] baseline %s : error (%s)\n",
                  label, re_str, conditionMessage(e)))
      NULL
    }
  )
  dt <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  if (is.null(m)) return(NULL)
  cat(sprintf("  [%s] baseline fit (%.0fs)%s\n", label, dt,
              if (isSingular(m)) " [singular]" else ""))
  m
}

# Fit GLMM trying each RE structure in the ladder, keep the richest converging.
# Returns the model, the structure used, the slope flag, and the dispersion.
fit_glmm_ladder <- function(outcome_lhs, fixed_rhs, data, label = "") {
  for (re in RE_LADDER) {
    f <- as.formula(sprintf("%s ~ %s + %s", outcome_lhs, fixed_rhs, re))
    t0 <- Sys.time()
    m <- tryCatch(
      suppressMessages(suppressWarnings(
        glmer(f, data = data, family = binomial, control = CTRL)
      )),
      error = function(e) {
        cat(sprintf("  [%s] %s : error (%s)\n",
                    label, re, conditionMessage(e)))
        NULL
      }
    )
    dt <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
    if (is.null(m)) next
    if (isSingular(m)) {
      cat(sprintf("  [%s] %s : singular (%.0fs), trying next\n",
                  label, re, dt))
      next
    }
    odr <- overdisp_ratio(m)
    slope <- has_state_slope(re)
    cat(sprintf("  [%s] CONVERGED with %s (%.0fs) | slope=%s | overdisp=%.2f\n",
                label, re, dt, slope, odr))
    if (!slope) {
      cat(sprintf("  [%s] NOTE: fell back to intercept-only; state-contrast SE is NOT slope-protected.\n",
                  label))
    }
    if (!is.na(odr) && odr > OVERDISP_WARN) {
      cat(sprintf("  [%s] WARNING: overdispersion ratio %.2f > %.1f; consider adding (1|obs_id) OLRE.\n",
                  label, odr, OVERDISP_WARN))
    }
    return(list(m = m, re_used = re, has_slope = slope, overdisp = odr))
  }
  cat(sprintf("  [%s] all RE structures failed\n", label))
  NULL
}

# Pull BH-corrected pairwise state contrasts as a data.frame.
state_contrasts_df <- function(m) {
  em <- emmeans(m, pairwise ~ state, adjust = "BH")
  as.data.frame(summary(em$contrasts))
}

# ── Load ───────────────────────────────────────────────────────────────────
cat(sprintf("Repo root:  %s\n", REPO_ROOT))
cat(sprintf("Input:      %s\n", INPUT_PATH))
cat(sprintf("Output dir: %s\n", OUTPUT_DIR))
cat(sprintf("Baseline comparison: %s\n", FIT_INTERCEPT_BASELINE))

if (!file.exists(INPUT_PATH)) stop(sprintf("Not found: %s", INPUT_PATH))

cat(sprintf("\nReading per-neuron data...\n"))
t0_load <- Sys.time()
d_raw <- read.csv(INPUT_PATH, stringsAsFactors = FALSE)
# Cohort + stimulus: READ-TIME filters, applied independently (see STIMS above).
.n0 <- nrow(d_raw)
d_raw <- d_raw[.dc$in_cohort_sub(d_raw$subject, d_raw$experiment) &
               d_raw$stimulus %in% STIMS, ]
cat(sprintf("[cohort] %s  stimuli=%s  popclass: %d -> %d rows\n",
            .dc$COHORT, paste(STIMS, collapse = "/"), .n0, nrow(d_raw)))
cat(sprintf("  %d rows in %.0fs\n", nrow(d_raw),
            as.numeric(difftime(Sys.time(), t0_load, units = "secs"))))

# ── Aggregate to (neuron x state x stim x threshold) counts ────────────────
cat("\nAggregating to (neuron x state x stimulus x threshold) counts...\n")
agg <- d_raw %>%
  group_by(subject, session, sep, region, stimulus, state, threshold,
           neuron_uid) %>%
  summarise(
    n_active_trials = n(),
    n_persister     = sum(is_persister),
    n_newcomer      = sum(is_newcomer),
    n_early_only    = sum(is_early_only),
    n_ongoer        = sum(is_ongoer),
    .groups = "drop"
  ) %>%
  filter(n_active_trials > 0)

cat(sprintf("  %d aggregated rows\n", nrow(agg)))
cat(sprintf("  median active trials per (neuron, state, stim): %d\n",
            median(agg$n_active_trials)))

agg$state    <- factor(agg$state, levels = c("W", "N", "R"))
agg$subject  <- factor(agg$subject)
agg$session  <- factor(agg$session)
agg$sep      <- factor(agg$sep)
agg$region   <- factor(agg$region)
agg$stimulus <- factor(agg$stimulus)
agg$neuron_uid <- factor(agg$neuron_uid)
# Probe x stimulus unit carrying the state random slope (S3A "probe_stim").
agg$sep_stim <- factor(paste(agg$sep, agg$stimulus, sep = ":"))

cat(sprintf("  levels: subjects=%d, sessions=%d, probes=%d, regions=%d, neurons=%d, sep_stim=%d\n",
            nlevels(agg$subject), nlevels(agg$session), nlevels(agg$sep),
            nlevels(agg$region), nlevels(agg$neuron_uid), nlevels(agg$sep_stim)))

# ── Main loop: GLMMs per class per threshold ───────────────────────────────
all_contrasts <- list()
all_emmeans   <- list()
all_by_stim   <- list()
conv_log      <- list()
baseline_cmp  <- list()

for (thr in THRESHOLDS) {
  cat(sprintf("\n%s\nThreshold: %s\n%s\n",
              strrep("=", 60), thr, strrep("=", 60)))

  dthr <- agg %>% filter(threshold == thr)
  cat(sprintf("  N = %d rows\n", nrow(dthr)))

  for (cls in names(CLASSES)) {
    label <- paste0(cls, "_", thr)
    count_col <- CLASSES[[cls]]
    cat(sprintf("\n----- %s -----\n", label))
    cat(sprintf("  Pooled fraction (%s): %.3f\n",
                cls, sum(dthr[[count_col]]) / sum(dthr$n_active_trials)))

    # Build cbind(yes, no) outcome expression
    yes_no <- sprintf("cbind(%s, n_active_trials - %s)",
                      count_col, count_col)

    # Primary model: state only, slope-first ladder
    out <- fit_glmm_ladder(yes_no, "state", dthr, label = label)
    conv_log[[length(conv_log) + 1]] <- data.frame(
      class       = cls,
      threshold   = thr,
      analysis    = "state_only",
      re_used     = if (is.null(out)) NA else out$re_used,
      has_slope   = if (is.null(out)) NA else out$has_slope,
      overdisp    = if (is.null(out)) NA else out$overdisp,
      converged   = !is.null(out),
      n_rows      = nrow(dthr),
      stringsAsFactors = FALSE
    )
    if (is.null(out)) next
    m <- out$m

    em <- emmeans(m, pairwise ~ state, adjust = "BH")

    cdf <- as.data.frame(summary(em$contrasts))
    cdf$class     <- cls
    cdf$threshold <- thr
    cdf$re_used   <- out$re_used
    cdf$has_slope <- out$has_slope
    cdf$overdisp  <- out$overdisp
    cdf$sig       <- fmt_star(cdf$p.value)
    all_contrasts[[length(all_contrasts) + 1]] <- cdf

    edf <- as.data.frame(summary(em$emmeans, type = "response"))
    edf$class     <- cls
    edf$threshold <- thr
    edf$re_used   <- out$re_used
    all_emmeans[[length(all_emmeans) + 1]] <- edf

    cat("\n  state contrasts (log-odds):\n")
    cdf_print <- cdf[, c("contrast", "estimate", "SE", "z.ratio", "p.value")]
    num_cols <- c("estimate", "SE", "z.ratio", "p.value")
    cdf_print[num_cols] <- round(cdf_print[num_cols], 4)
    print(cdf_print, row.names = FALSE)

    # ── Before/after baseline: refit the OLD intercept-only FULL_RE model ──
    # so the inflation in the prior Table S8a is quantified, not asserted.
    if (FIT_INTERCEPT_BASELINE) {
      cat("\n  [baseline] refitting old intercept-only FULL_RE for comparison...\n")
      mb <- fit_glmm_one(yes_no, "state", BASELINE_RE, dthr, label = label)
      if (!is.null(mb)) {
        cb <- state_contrasts_df(mb)
        odr_b <- overdisp_ratio(mb)
        merged <- merge(
          cb[, c("contrast", "SE", "z.ratio")],
          cdf[, c("contrast", "SE", "z.ratio")],
          by = "contrast", suffixes = c("_baseline", "_slope")
        )
        merged$class            <- cls
        merged$threshold        <- thr
        merged$re_baseline      <- BASELINE_RE
        merged$re_slope         <- out$re_used
        merged$overdisp_baseline <- odr_b
        merged$overdisp_slope    <- out$overdisp
        merged$z_shrink_factor   <- merged$z.ratio_baseline / merged$z.ratio_slope
        baseline_cmp[[length(baseline_cmp) + 1]] <- merged
        cat(sprintf("  [baseline] overdisp(old)=%.2f vs overdisp(new)=%.2f\n",
                    odr_b, out$overdisp))
        cat("  [baseline] |z| old -> new:\n")
        bp <- merged[, c("contrast", "z.ratio_baseline", "z.ratio_slope",
                         "z_shrink_factor")]
        bp[, -1] <- round(bp[, -1], 2)
        print(bp, row.names = FALSE)
      }
    }

    # ── State x stimulus interaction model (bs1sd only; p95 is robustness) ──
    if (thr == "bs1sd") {
      label_stim <- paste0(label, "_x_stim")
      cat(sprintf("\n  state x stimulus model:\n"))
      out_stim <- fit_glmm_ladder(yes_no, "state * stimulus", dthr,
                                   label = label_stim)
      conv_log[[length(conv_log) + 1]] <- data.frame(
        class     = cls, threshold = thr,
        analysis  = "state_x_stim",
        re_used   = if (is.null(out_stim)) NA else out_stim$re_used,
        has_slope = if (is.null(out_stim)) NA else out_stim$has_slope,
        overdisp  = if (is.null(out_stim)) NA else out_stim$overdisp,
        converged = !is.null(out_stim),
        n_rows    = nrow(dthr),
        stringsAsFactors = FALSE
      )
      if (!is.null(out_stim)) {
        a <- car::Anova(out_stim$m, type = 3)
        adf <- as.data.frame(a)
        adf$Term     <- rownames(adf)
        adf$class    <- cls
        adf$re_used  <- out_stim$re_used
        safe_write_csv(
          adf,
          file.path(OUTPUT_DIR,
                    sprintf("popclass_glmm_anova_%s%s.csv", cls, OUT_SUFFIX))
        )
        cat("  Type III Wald chi-squared:\n")
        print(a)

        em_stim <- emmeans(out_stim$m, pairwise ~ state | stimulus,
                           adjust = "BH")
        cdf_stim <- as.data.frame(summary(em_stim$contrasts))
        cdf_stim$class     <- cls
        cdf_stim$threshold <- thr
        cdf_stim$re_used   <- out_stim$re_used
        cdf_stim$has_slope <- out_stim$has_slope
        cdf_stim$overdisp  <- out_stim$overdisp
        cdf_stim$sig       <- fmt_star(cdf_stim$p.value)
        all_by_stim[[length(all_by_stim) + 1]] <- cdf_stim
      }
    }
  }
}

# ── Export ─────────────────────────────────────────────────────────────────
cat(sprintf("\n%s\nEXPORT\n%s\n", strrep("=", 60), strrep("=", 60)))

if (length(all_contrasts)) {
  cdf <- do.call(rbind, all_contrasts)
  p <- safe_write_csv(cdf, file.path(OUTPUT_DIR, paste0("popclass_glmm_contrasts", OUT_SUFFIX, ".csv")))
  cat(sprintf("Contrasts:        %s (%d rows)\n", p, nrow(cdf)))
}
if (length(all_emmeans)) {
  edf <- do.call(rbind, all_emmeans)
  p <- safe_write_csv(edf, file.path(OUTPUT_DIR, paste0("popclass_glmm_emmeans", OUT_SUFFIX, ".csv")))
  cat(sprintf("EMMs:             %s (%d rows)\n", p, nrow(edf)))
}
if (length(all_by_stim)) {
  bdf <- do.call(rbind, all_by_stim)
  p <- safe_write_csv(bdf, file.path(OUTPUT_DIR, paste0("popclass_glmm_by_stim", OUT_SUFFIX, ".csv")))
  cat(sprintf("By-stim:          %s (%d rows)\n", p, nrow(bdf)))
}
if (length(conv_log)) {
  cnv <- do.call(rbind, conv_log)
  p <- safe_write_csv(cnv, file.path(OUTPUT_DIR, paste0("popclass_glmm_convergence", OUT_SUFFIX, ".csv")))
  cat(sprintf("Convergence:      %s (%d rows)\n", p, nrow(cnv)))
}
if (length(baseline_cmp)) {
  bcmp <- do.call(rbind, baseline_cmp)
  p <- safe_write_csv(bcmp, file.path(OUTPUT_DIR, paste0("popclass_glmm_baseline_vs_slope", OUT_SUFFIX, ".csv")))
  cat(sprintf("Baseline vs slope: %s (%d rows)\n", p, nrow(bcmp)))
}

# ── Audit summary to console ────────────────────────────────────────────────
if (length(conv_log)) {
  cnv <- do.call(rbind, conv_log)
  n_slope <- sum(cnv$has_slope %in% TRUE)
  n_fall  <- sum(cnv$has_slope %in% FALSE)
  cat(sprintf("\nFits retaining a state slope: %d / %d converged\n",
              n_slope, sum(cnv$converged)))
  if (n_fall > 0) {
    cat(sprintf("  %d fit(s) fell back to intercept-only (SE not slope-protected) — see convergence CSV.\n",
                n_fall))
  }
  hi <- cnv[!is.na(cnv$overdisp) & cnv$overdisp > OVERDISP_WARN, ]
  if (nrow(hi) > 0) {
    cat(sprintf("  %d fit(s) with overdispersion > %.1f — consider OLRE:\n",
                nrow(hi), OVERDISP_WARN))
    print(hi[, c("class", "threshold", "analysis", "overdisp")], row.names = FALSE)
  }
}

cat("\nDone.\n")