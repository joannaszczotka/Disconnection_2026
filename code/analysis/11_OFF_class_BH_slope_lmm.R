# 11_OFF_class_BH_slope_lmm.R
#
# Slope-corrected version of run_off_lmm_bh.R.
#
# Two-panel supplementary stats for OFF-period effects in NREM cortex:
#   Panel A: per-trial class composition (4 LMMs, one per class)
#   Panel B: per-trial cosine similarity to wake template (3 per-stim LMMs
#            + 1 pooled LMM)
#
# ── Change vs run_off_lmm_bh.R ──────────────────────────────────────────────
# The previous version fit per-trial LMMs with random INTERCEPTS only:
#     metric ~ has_off + late_fr + (1|subject) + (1|experiment) + (1|probe)
# On tens of thousands of trial rows that leaves the has_off contrast SE
# reflecting the trial count rather than between-unit variability in the OFF
# effect, deflating the SE and inflating |t| (df ~ 34k, |t| up to ~60 in the
# prior Table S10). This is the same pseudoreplication issue corrected in the
# population-class GLMM (Table S8).
#
# Fix: carry a by-INSERTION random SLOPE for has_off, grouped on
# subject_expt_probe (the 123 unique probe insertions), so the contrast SE
# reflects between-insertion variability in the OFF effect:
#     metric ~ has_off + late_fr + (1|subject) + (1 + has_off | subject_expt_probe)
# (An earlier version grouped on `probe`, the 6-level physical probe-slot id,
# which pinned the df at ~5; subject_expt_probe is the correct recording unit.
# The 2-level `experiment` intercept is dropped.) The slope is tried correlated
# -> uncorrelated -> slope-on-subject before the ladder falls back to an
# intercept-only structure as a floor. Whether a slope was retained is recorded
# per fit.
#
# NOTE: these are Gaussian LMMs (continuous class fractions / cosine), so there
# is no overdispersion / OLRE concept here as there was in the binomial S7 GLMM
# — only the random slope is at issue. Satterthwaite df (lmerTest) will reflect
# the slope-protected structure.
#
# FIT_INTERCEPT_BASELINE (default TRUE) additionally refits the old
# intercept-only structure for each stratum and records the old |t| next to the
# new |t|, so the de-inflation is visible (set FALSE for the final run).
#
# Benjamini-Hochberg FDR: across the 4 classes in Panel A; across the 3 stimuli
# in Panel B (pooled row carries its raw p value).
#
# Output: data/r_stats/off_lmm/off_lmm_combined_bh_slope.csv
#         (original off_lmm_combined.csv and _bh.csv preserved)
#
# Run from repo root:
#   Rscript code/analysis/11_OFF_class_BH_slope_lmm.R

suppressPackageStartupMessages({
  library(lme4)
  library(lmerTest)
  library(dplyr)
})

# -- Paths ------------------------------------------------------------------
script_path <- tryCatch(
  normalizePath(sub("--file=", "", commandArgs(trailingOnly = FALSE)[
    grep("--file=", commandArgs(trailingOnly = FALSE))
  ])),
  error = function(e) NA
)
if (is.na(script_path) || length(script_path) == 0) {
  REPO_ROOT <- normalizePath(".")
} else {
  REPO_ROOT <- normalizePath(file.path(dirname(script_path), "..", ".."))
}

# -- Inputs (repo-relative) --------------------------------------------------
# Per-trial CSVs are read from inside the repo. Drop the four prepared files
# into data/r_stats/off_lmm/inputs/, preserving the subfolders below
# (see that folder's README.md for the expected columns).
source(file.path(REPO_ROOT, "code", "config.R")); .dp <- disco_paths(REPO_ROOT)  # variant-aware paths
.dc <- disco_cohort(REPO_ROOT)     # DISCO_COHORT: run this with standard
# The per-trial inputs are the 31-animal SUPERSET and carry the FAST_ISI animals'
# relabelled stimuli. Both are filtered at read time, independently, as in
# 10_subcx_cos_lmm.R. Before 2026-11-17 this script had neither, so ~3,500 train /
# omission trials were in the pooled table-S10 models (per-stimulus fits were clean).
STIMS <- c("flash", "click", "puff")
keep_cohort <- function(d, label) {
  n0 <- nrow(d)
  d <- d[.dc$in_cohort(d$subject_expt_probe) & d$stimulus %in% STIMS, ]
  cat(sprintf("  %s: cohort=%s stimuli=%s : %d -> %d rows\n", label, .dc$COHORT,
              paste(STIMS, collapse = "/"), n0, nrow(d)))
  d
}
IN_DIR    <- file.path(.dp$R_STATS, "off_lmm", "inputs")
PC_PATH   <- file.path(IN_DIR, "population_classes_v14_200ms_per_trial",
                       "per_trial.csv")
OFF_PATH  <- file.path(IN_DIR, "off_truncation_aligned", "per_trial.csv")
COS_PATH  <- file.path(IN_DIR, "cosine_hybrid_per_trial",
                       "per_trial_cosine.csv")
TIME_PATH <- file.path(IN_DIR, "cosine_hybrid_per_trial", "time_grid.csv")

for (p in c(PC_PATH, OFF_PATH, COS_PATH, TIME_PATH)) {
  if (!file.exists(p))
    stop(sprintf("Input not found:\n  %s\nPlace the prepared per-trial inputs under:\n  %s",
                 p, IN_DIR))
}

OUT_DIR <- file.path(.dp$R_STATS, "off_lmm")
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)

# Suffix on output so neither the original Holm CSV nor the _bh CSV is overwritten
OUT_SUFFIX <- "_bh_slope"

# Refit old intercept-only structure per stratum for a before/after |t| column.
FIT_INTERCEPT_BASELINE <- TRUE

cat(sprintf("REPO_ROOT: %s\nOUT_DIR:   %s\nOUT_SUFFIX:  %s\nBaseline:   %s\n",
            REPO_ROOT, OUT_DIR, OUT_SUFFIX, FIT_INTERCEPT_BASELINE))

# -- Constants --------------------------------------------------------------
METRICS   <- c("persister", "early_only", "newcomer", "ongoer")
THRESHOLD <- "bs1sd"
KEY_COLS  <- c("subject_expt_probe", "region", "stimulus", "state",
               "trial_idx")
COS_WIN   <- c(0.05, 0.20)

# Random-effects ladder: has_off slope first, intercept-only floor last.
# NOTE: the slope/intercepts are grouped on subject_expt_probe (the 123 unique
# probe INSERTIONS), NOT on `probe`, which is the 6-level physical probe-slot
# identifier (imec0-5) reused across all mice. Grouping on the 6-slot `probe`
# pinned the Satterthwaite df at 5; subject_expt_probe is the correct recording
# unit. The 2-level `experiment` random intercept is dropped (a variance from
# 2 groups is not usefully estimable); the animal level is carried by subject.
RE_LADDER <- c(
  "(1 | subject) + (1 + has_off | subject_expt_probe)",   # primary
  "(1 | subject) + (1 + has_off || subject_expt_probe)",  # uncorrelated slope
  "(1 + has_off || subject) + (1 | subject_expt_probe)",  # slope at animal level
  "(1 | subject) + (1 | subject_expt_probe)"              # intercept-only floor
)
# Baseline = the previously-reported structure (intercept-only, grouped on the
# 6-level probe slot), kept verbatim so Panel C's before/after shows the full
# correction (slot-grouping -> insertion-grouping + random slope).
BASELINE_RE <- "(1 | subject) + (1 | experiment) + (1 | probe)"

re_has_slope <- function(re) grepl("has_off", re, fixed = TRUE)

fmt_star <- function(p) {
  ifelse(is.na(p), "\u2014",
    ifelse(p < 0.001, "***",
      ifelse(p < 0.01, "**",
        ifelse(p < 0.05, "*", "n.s."))))
}

extract_has_off <- function(m) {
  s <- summary(m)$coefficients
  key <- grep("^has_off", rownames(s), value = TRUE)
  if (length(key) == 0) {
    return(data.frame(estimate = NA, se = NA, df = NA, t = NA, p = NA))
  }
  key <- key[1]
  data.frame(
    estimate = s[key, "Estimate"],
    se       = s[key, "Std. Error"],
    df       = s[key, "df"],
    t        = s[key, "t value"],
    p        = s[key, "Pr(>|t|)"]
  )
}

# Fit with the slope-first ladder; keep the richest converging structure.
fit_lmm_ladder <- function(fixed_rhs, data, label = "") {
  for (re in RE_LADDER) {
    f <- as.formula(paste(fixed_rhs, "+", re))
    m <- tryCatch(
      suppressMessages(suppressWarnings(lmer(f, data = data))),
      error = function(e) {
        cat(sprintf("  [%s] %s : error (%s)\n", label, re, conditionMessage(e)))
        NULL
      }
    )
    if (is.null(m)) next
    if (isSingular(m)) {
      cat(sprintf("  [%s] %s : singular, trying next\n", label, re))
      next
    }
    sl <- re_has_slope(re)
    cat(sprintf("  [%s] CONVERGED: %s | slope=%s\n", label, re, sl))
    if (!sl) cat(sprintf("  [%s] NOTE: fell back to intercept-only; SE not slope-protected.\n", label))
    return(list(m = m, re = re, has_slope = sl))
  }
  cat(sprintf("  [%s] all RE structures failed\n", label))
  NULL
}

# Old intercept-only fit, for the before/after |t| comparison.
fit_baseline <- function(fixed_rhs, data) {
  m <- tryCatch(
    suppressMessages(suppressWarnings(
      lmer(as.formula(paste(fixed_rhs, "+", BASELINE_RE)), data = data)
    )),
    error = function(e) NULL
  )
  if (is.null(m)) return(data.frame(t = NA, df = NA, p = NA, se = NA))
  extract_has_off(m)[, c("t", "df", "p", "se")]
}

probe_mean_sem <- function(d, col_name, off_value) {
  sub <- d[d$has_off == off_value & is.finite(d[[col_name]]), ]
  if (nrow(sub) == 0) return(c(NA, NA))
  pm <- sub %>%
    group_by(subject_expt_probe) %>%
    summarise(m = mean(.data[[col_name]], na.rm = TRUE), .groups = "drop") %>%
    pull(m)
  c(mean(pm, na.rm = TRUE),
    sd(pm, na.rm = TRUE) / sqrt(sum(is.finite(pm))))
}

# ============================================================================
# Load
# ============================================================================
cat("\nReading class data:", PC_PATH, "\n")
pc_all <- keep_cohort(read.csv(PC_PATH, stringsAsFactors = FALSE), "classes")

cat("Reading OFF data:", OFF_PATH, "\n")
off_all <- keep_cohort(read.csv(OFF_PATH, stringsAsFactors = FALSE), "OFF")

for (c in c("subject", "experiment", "probe")) {
  if (!c %in% names(off_all)) {
    stop(sprintf("Required column '%s' missing from off_all", c))
  }
}

# ============================================================================
# Panel A: class composition
# ============================================================================
cat("\n", strrep("=", 60), "\nPanel A: class composition\n",
    strrep("=", 60), "\n", sep = "")

pc_thr <- pc_all[pc_all$threshold == THRESHOLD, ]
merged_c <- inner_join(pc_thr, off_all, by = KEY_COLS, suffix = c("", "_off"))
nrem_c <- merged_c[merged_c$state == "N", ]
nrem_c <- nrem_c[complete.cases(nrem_c[, c(METRICS, "late_fr")]), ]
nrem_c$has_off <- as.logical(nrem_c$has_truncating_off)
nrem_c$subject    <- factor(nrem_c$subject)
nrem_c$experiment <- factor(nrem_c$experiment)
nrem_c$probe      <- factor(nrem_c$probe)
nrem_c$subject_expt_probe <- factor(nrem_c$subject_expt_probe)

cat(sprintf("Filtered to NREM cortex: %d trial-region rows, %d subjects, %d probe-slots, %d insertions (subject_expt_probe)\n",
            nrow(nrem_c), nlevels(nrem_c$subject),
            nlevels(nrem_c$probe), nlevels(nrem_c$subject_expt_probe)))
cat(sprintf("  has_off: %d / %d  (OFF / no-OFF)\n",
            sum(nrem_c$has_off), sum(!nrem_c$has_off)))

class_rows <- list()
for (met in METRICS) {
  cat(sprintf("\n  -- class: %s --\n", met))
  fixed_rhs <- sprintf("%s ~ has_off + late_fr", met)
  out <- fit_lmm_ladder(fixed_rhs, nrem_c, label = met)
  if (is.null(out)) next
  m <- out$m

  fit <- extract_has_off(m)
  base <- if (FIT_INTERCEPT_BASELINE) fit_baseline(fixed_rhs, nrem_c)
          else data.frame(t = NA, df = NA, p = NA, se = NA)
  if (FIT_INTERCEPT_BASELINE && is.finite(base$t) && is.finite(fit$t)) {
    cat(sprintf("    |t| intercept-only -> slope: %.1f -> %.1f (%.1fx)\n",
                abs(base$t), abs(fit$t), abs(base$t) / abs(fit$t)))
  }
  mn_no   <- probe_mean_sem(nrem_c, met, FALSE)
  mn_yes  <- probe_mean_sem(nrem_c, met, TRUE)
  class_rows[[length(class_rows) + 1]] <- data.frame(
    panel    = "class",
    stratum  = met,
    n_no_off = sum(!nrem_c$has_off),
    n_off    = sum(nrem_c$has_off),
    mean_no  = mn_no[1],  sem_no  = mn_no[2],
    mean_yes = mn_yes[1], sem_yes = mn_yes[2],
    estimate = fit$estimate, se = fit$se,
    df = fit$df, t = fit$t, p = fit$p,
    re_used = out$re, has_slope = out$has_slope,
    t_baseline = base$t, df_baseline = base$df, se_baseline = base$se
  )
  cat(sprintf("    \u03b2=%+.4f  SE=%.4f  df=%.0f  t=%+.2f  p=%.3g\n",
              fit$estimate, fit$se, fit$df, fit$t, fit$p))
}
class_df <- do.call(rbind, class_rows)
# BH-FDR across the 4 classes
class_df$p_fdr <- p.adjust(class_df$p, method = "BH")

# ============================================================================
# Panel B: cosine similarity
# ============================================================================
cat("\n", strrep("=", 60), "\nPanel B: cosine similarity\n",
    strrep("=", 60), "\n", sep = "")

cos_all   <- keep_cohort(read.csv(COS_PATH, stringsAsFactors = FALSE), "cosine")
time_grid <- read.csv(TIME_PATH, stringsAsFactors = FALSE)$time_s

cos_cols <- grep("^cos_", names(cos_all), value = TRUE)
ord <- order(as.integer(sub("cos_", "", cos_cols)))
cos_cols <- cos_cols[ord]
stopifnot(length(cos_cols) == length(time_grid))

in_win <- which(time_grid >= COS_WIN[1] & time_grid <= COS_WIN[2])
cat(sprintf("Cosine window: %.0f-%.0f ms  (%d time bins)\n",
            COS_WIN[1] * 1000, COS_WIN[2] * 1000, length(in_win)))
cos_all$mean_cos_win <- rowMeans(cos_all[, cos_cols[in_win]], na.rm = TRUE)

merged_b <- inner_join(
  cos_all[, c(KEY_COLS, "mean_cos_win")],
  off_all,
  by = KEY_COLS,
  suffix = c("", "_off")
)
nrem_b <- merged_b[merged_b$state == "N", ]
nrem_b <- nrem_b[is.finite(nrem_b$mean_cos_win), ]
nrem_b$has_off    <- as.logical(nrem_b$has_truncating_off)
nrem_b$subject    <- factor(nrem_b$subject)
nrem_b$experiment <- factor(nrem_b$experiment)
nrem_b$probe      <- factor(nrem_b$probe)
nrem_b$subject_expt_probe <- factor(nrem_b$subject_expt_probe)
nrem_b$stimulus   <- factor(nrem_b$stimulus)

cat(sprintf("Filtered to NREM cortex: %d trial-region rows\n", nrow(nrem_b)))

cos_rows <- list()

stims <- levels(nrem_b$stimulus)
for (stim in stims) {
  cat(sprintf("\n  -- cosine: %s --\n", stim))
  dsub <- nrem_b[nrem_b$stimulus == stim, ]
  if (nrow(dsub) < 50) {
    cat("    insufficient rows; skipping\n"); next
  }
  fixed_rhs <- "mean_cos_win ~ has_off"
  out <- fit_lmm_ladder(fixed_rhs, dsub, label = paste0("cos_", stim))
  if (is.null(out)) next
  m <- out$m

  fit <- extract_has_off(m)
  base <- if (FIT_INTERCEPT_BASELINE) fit_baseline(fixed_rhs, dsub)
          else data.frame(t = NA, df = NA, p = NA, se = NA)
  if (FIT_INTERCEPT_BASELINE && is.finite(base$t) && is.finite(fit$t)) {
    cat(sprintf("    |t| intercept-only -> slope: %.1f -> %.1f (%.1fx)\n",
                abs(base$t), abs(fit$t), abs(base$t) / abs(fit$t)))
  }
  mn_no  <- probe_mean_sem(dsub, "mean_cos_win", FALSE)
  mn_yes <- probe_mean_sem(dsub, "mean_cos_win", TRUE)
  cos_rows[[length(cos_rows) + 1]] <- data.frame(
    panel    = "cosine",
    stratum  = stim,
    n_no_off = sum(!dsub$has_off),
    n_off    = sum(dsub$has_off),
    mean_no  = mn_no[1],  sem_no  = mn_no[2],
    mean_yes = mn_yes[1], sem_yes = mn_yes[2],
    estimate = fit$estimate, se = fit$se,
    df = fit$df, t = fit$t, p = fit$p,
    re_used = out$re, has_slope = out$has_slope,
    t_baseline = base$t, df_baseline = base$df, se_baseline = base$se
  )
  cat(sprintf("    \u03b2=%+.4f  SE=%.4f  df=%.0f  t=%+.2f  p=%.3g\n",
              fit$estimate, fit$se, fit$df, fit$t, fit$p))
}

cat("\n  -- cosine: pooled (all stimuli, controlling for stimulus) --\n")
fixed_rhs_pool <- "mean_cos_win ~ has_off + stimulus"
out_pool <- fit_lmm_ladder(fixed_rhs_pool, nrem_b, label = "cos_pooled")
fit_pool <- extract_has_off(out_pool$m)
base_pool <- if (FIT_INTERCEPT_BASELINE) {
  fit_baseline(fixed_rhs_pool, nrem_b)
} else {
  data.frame(t = NA, df = NA, p = NA, se = NA)
}
if (FIT_INTERCEPT_BASELINE && is.finite(base_pool$t) && is.finite(fit_pool$t)) {
  cat(sprintf("    |t| intercept-only -> slope: %.1f -> %.1f (%.1fx)\n",
              abs(base_pool$t), abs(fit_pool$t), abs(base_pool$t) / abs(fit_pool$t)))
}
mn_no  <- probe_mean_sem(nrem_b, "mean_cos_win", FALSE)
mn_yes <- probe_mean_sem(nrem_b, "mean_cos_win", TRUE)
cos_rows[[length(cos_rows) + 1]] <- data.frame(
  panel    = "cosine",
  stratum  = "Pooled",
  n_no_off = sum(!nrem_b$has_off),
  n_off    = sum(nrem_b$has_off),
  mean_no  = mn_no[1],  sem_no  = mn_no[2],
  mean_yes = mn_yes[1], sem_yes = mn_yes[2],
  estimate = fit_pool$estimate, se = fit_pool$se,
  df = fit_pool$df, t = fit_pool$t, p = fit_pool$p,
  re_used = out_pool$re, has_slope = out_pool$has_slope,
  t_baseline = base_pool$t, df_baseline = base_pool$df, se_baseline = base_pool$se
)
cat(sprintf("    \u03b2=%+.4f  SE=%.4f  df=%.0f  t=%+.2f  p=%.3g\n",
            fit_pool$estimate, fit_pool$se, fit_pool$df,
            fit_pool$t, fit_pool$p))

cos_df <- do.call(rbind, cos_rows)
# BH-FDR across the per-stim contrasts only; pooled carries raw p
stim_mask <- cos_df$stratum %in% stims
cos_df$p_fdr <- NA_real_
cos_df$p_fdr[stim_mask]  <- p.adjust(cos_df$p[stim_mask], method = "BH")
cos_df$p_fdr[!stim_mask] <- cos_df$p[!stim_mask]

# ============================================================================
# Combine and export
# ============================================================================
combined <- rbind(class_df, cos_df)
combined$sig <- fmt_star(combined$p_fdr)

out_path <- file.path(OUT_DIR, sprintf("off_lmm_combined%s.csv", OUT_SUFFIX))
write.csv(combined, out_path, row.names = FALSE)
cat(sprintf("\nSaved %s  (%d rows)\n", out_path, nrow(combined)))
cat("\nColumns:", paste(names(combined), collapse = ", "), "\n")
print(combined[, c("panel", "stratum", "estimate", "se", "t", "p_fdr",
                   "sig", "has_slope", "t_baseline")])

# Slope-retention audit to console
n_fall <- sum(combined$has_slope %in% FALSE)
if (n_fall > 0) {
  cat(sprintf("\n%d stratum/strata fell back to intercept-only (SE not slope-protected):\n", n_fall))
  print(combined[combined$has_slope %in% FALSE, c("panel", "stratum", "re_used")])
}
cat("\nDone.\n")