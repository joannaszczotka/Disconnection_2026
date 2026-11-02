# 10_subcx_cos_lmm.R
#
# Subcortical analogue of 9_cosinesimilarity_lmm.R, used to populate the inset
# stars in fig S17. Four models — one per inset bracket:
#   m2_tau_within_state_thal    : log(t½), thalamus
#   m2_tau_within_state_bs      : log(t½), brainstem
#   m1b_peak_cos_wake_template_thal : peak cos to wake template, thalamus
#   m1b_peak_cos_wake_template_bs   : peak cos to wake template, brainstem
#
# RE structure (with singular-fit ladder):
#   (1|subject) + (1|session) + (1|sep) + (1|region) + (1|sep:region)
#     -> drop sep:region -> drop session -> drop sep -> drop region.
#
# If emmeans fails (Lapack dgesv singularity at contrast time, even with
# isSingular()==FALSE), the model is automatically refit with sep:region
# forbidden from the ladder.
#
# t½ is log-transformed before fitting (heavy-tailed, multiplicative scale);
# peak cosine is fit on the raw scale. Star labels are the only thing the
# figure reads, so the log scale is transparent to it.
#
# Inputs:
#   data/processed/cosine_curves/cosine_hybrid_subcort/cosine_curves.csv         (within-state)
#   data/processed/cosine_curves/cosine_hybrid_subcort/time_grid.csv
#   data/processed/cosine_curves/cosine_wake_template_subcort/cosine_curves.csv  (wake template)
#   data/processed/cosine_curves/cosine_wake_template_subcort/time_grid.csv
#
# Output:
#   data/r_stats/cosine/lmm_contrasts_subcort.csv

suppressPackageStartupMessages({
  library(lme4); library(lmerTest); library(emmeans); library(dplyr)
})

# ── PATHS ──────────────────────────────────────────────────────────────────
args <- commandArgs(trailingOnly = FALSE)
script_arg <- grep("^--file=", args, value = TRUE)
if (length(script_arg) > 0) {
  script_path <- normalizePath(sub("^--file=", "", script_arg[1]))
  REPO_ROOT <- dirname(dirname(dirname(script_path)))
} else {
  REPO_ROOT <- normalizePath(file.path(dirname(sys.frame(1)$ofile), "..", ".."))
}
source(file.path(REPO_ROOT, "code", "config.R"))
.dp <- disco_paths(REPO_ROOT)      # variant- / artifact-aware paths
.dc <- disco_cohort(REPO_ROOT)     # DISCO_COHORT: run this with standard (28 animals)
PSTH_DIR <- file.path(.dp$PROCESSED, "cosine_curves")
OUT_DIR  <- file.path(.dp$R_STATS, "cosine")
dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)

WS_CURVES <- file.path(PSTH_DIR, "cosine_hybrid_subcort", "cosine_curves.csv")
WS_TIME   <- file.path(PSTH_DIR, "cosine_hybrid_subcort", "time_grid.csv")
WT_CURVES <- file.path(PSTH_DIR, "cosine_wake_template_subcort", "cosine_curves.csv")
WT_TIME   <- file.path(PSTH_DIR, "cosine_wake_template_subcort", "time_grid.csv")

OUT_CSV   <- file.path(OUT_DIR, "lmm_contrasts_subcort.csv")

THAL_FAMS <- c("Thal_FO", "Thal_HO")
BS_FAMS   <- c("BS")
STATES    <- c("W", "N", "R")

# The cosine products are the 31-animal SUPERSET and carry the FAST_ISI animals'
# relabelled stimuli. Both are filtered below, independently: the cohort filter is the
# stated choice, the stimulus guard makes sure fast_isi_click / omission cannot enter
# even under DISCO_COHORT=extended. Before 2026-10-27 this script had neither, so the
# contrasts were fit on 31 animals while figS18 plotted 28.
STIMS     <- c("flash", "click", "puff")

# ── HELPERS ────────────────────────────────────────────────────────────────
time_to_half_peak <- function(t_ms, y) {
  pk <- which.max(y); pv <- y[pk]
  if (!is.finite(pv) || pv <= 0) return(NA_real_)
  hv <- pv / 2
  post <- y[pk:length(y)]; tpost <- t_ms[pk:length(t_ms)]
  below <- which(post <= hv)
  if (length(below) == 0) return(NA_real_)
  fb <- below[1]
  if (fb == 1) return(0)
  ya <- post[fb - 1]; yb <- post[fb]
  ta <- tpost[fb - 1]; tb <- tpost[fb]
  frac <- if (ya != yb) (ya - hv) / (ya - yb) else 0
  (ta + frac * (tb - ta)) - t_ms[pk]
}

# one row per (sep × stimulus × state × region) — same unit as the figure inset dots
# `log_value`: if TRUE, value <- log(value) (used for t½)
build_session_metrics <- function(curves_csv, time_csv, state_col,
                                  fams, value_fn, log_value = FALSE) {
  df <- read.csv(curves_csv, stringsAsFactors = FALSE)
  t_ms <- read.csv(time_csv)$time_s * 1000
  cos_cols <- grep("^cos_", names(df), value = TRUE)
  cos_cols <- cos_cols[order(as.integer(sub("cos_", "", cos_cols)))]
  n0 <- nrow(df)
  df <- df %>% filter(.dc$in_cohort(subject_expt_probe), stimulus %in% STIMS)
  cat(sprintf("    cohort=%s stimuli=%s : %d -> %d rows, %d subjects\n",
              .dc$COHORT, paste(STIMS, collapse = "/"), n0, nrow(df),
              length(unique(sub("_discoflow.*", "", df$subject_expt_probe)))))
  df <- df %>% filter(family %in% fams, .data[[state_col]] %in% STATES)

  if (nrow(df) == 0) return(NULL)

  agg <- df %>%
    group_by(subject_expt_probe, region, stimulus, .data[[state_col]]) %>%
    summarise(across(all_of(cos_cols), \(x) mean(x, na.rm = TRUE)),
              .groups = "drop")
  names(agg)[names(agg) == state_col] <- "state"

  mat <- as.matrix(agg[, cos_cols])
  raw <- apply(mat, 1, function(row) value_fn(t_ms, row))
  agg$value_raw <- raw
  agg$value <- if (log_value) {
    ifelse(is.finite(raw) & raw > 0, log(raw), NA_real_)
  } else raw

  agg$state    <- factor(agg$state, levels = STATES)
  agg$sep      <- as.factor(agg$subject_expt_probe)
  agg$subject  <- as.factor(sub("_discoflow.*", "", agg$subject_expt_probe))
  agg$session  <- as.factor(paste(agg$subject, "_S", sep = ""))
  agg$region   <- as.factor(agg$region)
  agg$stimulus <- as.factor(agg$stimulus)
  agg %>% filter(is.finite(value))
}

# Fit ladder
RE_LADDER <- c(
  "(1 | subject) + (1 | session) + (1 | sep) + (1 | region) + (1 | sep:region)",
  "(1 | subject) + (1 | session) + (1 | sep) + (1 | region)",
  "(1 | subject) + (1 | sep) + (1 | region)",
  "(1 | subject) + (1 | region)",
  "(1 | subject)"
)

# Fit with ladder; if `forbid` lists any RE terms, they are stripped from
# every rung before fitting. Caller uses this to refit without sep:region
# when emmeans fails downstream.
fit_lmm <- function(d, label, forbid = character()) {
  ladder <- RE_LADDER
  for (term in forbid) {
    pat1 <- paste0(" \\+ \\(1 \\| ", gsub(":", "\\\\:", term), "\\)")
    pat2 <- paste0("\\(1 \\| ", gsub(":", "\\\\:", term), "\\) \\+ ")
    ladder <- sapply(ladder, function(s) sub(pat1, "", s), USE.NAMES = FALSE)
    ladder <- sapply(ladder, function(s) sub(pat2, "", s), USE.NAMES = FALSE)
  }
  ladder <- unique(ladder)

  fit <- NULL
  for (re_str in ladder) {
    f <- as.formula(paste("value ~ state +", re_str))
    cand <- tryCatch(
      lmer(f, data = d, REML = TRUE,
           control = lmerControl(optimizer = "bobyqa",
                                 optCtrl = list(maxfun = 1e5))),
      error = function(e) NULL)
    if (is.null(cand)) next
    if (is.null(fit)) fit <- cand
    if (!isSingular(cand, tol = 1e-4)) { fit <- cand; break }
  }

  if (!is.null(fit)) {
    cat("  [", label, "] RE:",
        paste(names(VarCorr(fit)), collapse = " / "),
        "  singular=", isSingular(fit), "\n", sep = "")
  } else {
    cat("  [", label, "] no model converged\n")
  }
  fit
}

star_of <- function(p) ifelse(p < .001, "***",
                       ifelse(p < .01,  "**",
                       ifelse(p < .05,  "*",  "n.s.")))

run_one <- function(model_name, d, label, forbid = character()) {
  cat("\n==", model_name, "==  n =", nrow(d),
      " sep =", length(unique(d$sep)),
      " region =", length(unique(d$region)), "\n", sep = " ")

  d <- droplevels(d)
  state_n <- table(d$state)
  cat("  state counts: ",
      paste(names(state_n), state_n, sep = "=", collapse = " "), "\n")
  if (nrow(d) < 20 || sum(state_n > 0) < 3 || min(state_n[state_n > 0]) < 5) {
    cat("  (insufficient state coverage, skipping)\n"); return(NULL)
  }

  fit <- tryCatch(fit_lmm(d, label, forbid = forbid),
                  error = function(e) {
                    cat("  fit_lmm failed:", conditionMessage(e), "\n"); NULL })
  if (is.null(fit)) return(NULL)

  con <- tryCatch({
    em <- emmeans(fit, ~ state)
    contrast(em, method = list("W - N" = c( 1, -1,  0),
                               "W - R" = c( 1,  0, -1),
                               "N - R" = c( 0,  1, -1)),
             adjust = "fdr")
  }, error = function(e) {
    cat("  emmeans failed:", conditionMessage(e),
        "\n  retrying with sep:region forbidden\n"); NULL })

  # Automatic retry: drop sep:region and refit if emmeans crashed
  if (is.null(con) && !"sep:region" %in% forbid) {
    return(run_one(model_name, d, label, forbid = c(forbid, "sep:region")))
  }
  if (is.null(con)) return(NULL)

  cs <- as.data.frame(summary(con, infer = c(TRUE, TRUE)))
  cs$model    <- model_name
  cs$star     <- star_of(cs$p.value)
  cs$contrast <- as.character(cs$contrast)
  cs
}

# ── BUILD PER-SESSION METRICS ──────────────────────────────────────────────
cat("Building session-level metrics...\n")
ws_state_col <- "state"
wt_state_col <- "measure_state"

tau_thal <- build_session_metrics(WS_CURVES, WS_TIME, ws_state_col,
                                  THAL_FAMS, time_to_half_peak, log_value = TRUE)
tau_bs   <- build_session_metrics(WS_CURVES, WS_TIME, ws_state_col,
                                  BS_FAMS,   time_to_half_peak, log_value = TRUE)
# Peak cosine is ~0.1-0.4, so on the raw scale the random-effect variances are ~1e-3
# and lmer reports "nearly unidentifiable: large eigenvalue ratio -- Rescale variables?"
# before emmeans dies on an exactly-singular Lapack solve. Multiplying by 100 is a pure
# change of units: estimates and SEs scale with it, t and p do not. Added 2026-10-27,
# when the 28-animal refit stopped converging at all on the raw scale.
PEAK_SCALE <- 100
pk_thal  <- build_session_metrics(WT_CURVES, WT_TIME, wt_state_col,
                                  THAL_FAMS, \(t, m) PEAK_SCALE * max(m, na.rm = TRUE),
                                  log_value = FALSE)
pk_bs    <- build_session_metrics(WT_CURVES, WT_TIME, wt_state_col,
                                  BS_FAMS,   \(t, m) PEAK_SCALE * max(m, na.rm = TRUE),
                                  log_value = FALSE)

# ── FIT FOUR MODELS ────────────────────────────────────────────────────────
rows <- list()
rows[[1]] <- run_one("m2_tau_within_state_thal",         tau_thal, "tau-thal")
rows[[2]] <- run_one("m2_tau_within_state_bs",           tau_bs,   "tau-bs")
rows[[3]] <- run_one("m1b_peak_cos_wake_template_thal",  pk_thal,  "peak-thal")
rows[[4]] <- run_one("m1b_peak_cos_wake_template_bs",    pk_bs,    "peak-bs")

out <- dplyr::bind_rows(rows[!sapply(rows, is.null)])
write.csv(out, OUT_CSV, row.names = FALSE)
cat("\nWrote ", OUT_CSV, " (", nrow(out), " contrast rows)\n", sep = "")
if (nrow(out) > 0)
  print(out[, c("model", "contrast", "estimate", "SE", "p.value", "star")])