# 5_baselineslog_lmm.R
#
# Linear mixed-effects model comparing baseline firing rate between
# sensory-responsive and non-responsive clusters, separately within each
# anatomical family and each state x stimulus condition.
#
# Model:  log2(baseline_hz) ~ is_responder + (1 | region) + (1 | subject)
#   - log2 transform with a 0.01 Hz floor: firing rates are heavy-tailed,
#     and a log transform makes them approximately Gaussian for the LMM.
#     Effect sizes become log2-fold changes, comparable across regions
#     and families regardless of absolute rate.
#   - (1 | region) random intercept: within a family (e.g. Cortex), regions
#     differ systematically in baseline rate (V1 vs RSP, etc.). Without
#     this term the SE treats neurons within a family as exchangeable;
#     with it, region-level clustering is properly accounted for. Falls
#     back to subject-only RE if the family contains a single region.
#   - REML estimation, bobyqa optimizer (lme4)
#   - Satterthwaite degrees of freedom (lmerTest)
#   - BH-FDR correction across anatomical groups within each state x
#     stimulus combination.
#   - floor_flag set when either group's mean baseline FR is <= 0.05 Hz,
#     marking contrasts where the log transform amplifies sampling noise.
#
# Inputs:  data/r_stats/baseline/baseline_fr_{state}_{stim}.csv
#          (must include columns: subject, region, family, is_responder,
#                                 baseline_hz)
# Outputs: data/r_stats/baseline/pvalues_baseline_{state}_{stim}.csv
#
# Usage from repo root:
#   Rscript code/analysis/5_baselineslog_lmm.R

suppressPackageStartupMessages({
  library(lme4)
  library(lmerTest)
})

# -- Paths: auto-detect repo root from script location ----------------------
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

source(file.path(REPO_ROOT, "code", "config.R")); .dp <- disco_paths(REPO_ROOT)  # variant-aware paths
.dc <- disco_cohort(REPO_ROOT)
INPUT_DIR  <- file.path(.dp$R_STATS, "baseline")
OUTPUT_DIR <- INPUT_DIR
dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)

# -- Parameters --------------------------------------------------------------
MIN_SUBJECTS  <- 3
MIN_EACH      <- 5      # min responders and min non-responders per family
ALPHA_FDR     <- 0.05
FR_FLOOR      <- 0.01   # firing-rate floor (Hz) applied before log2
FLOOR_FLAG_AT <- 0.05   # flag contrast if either group mean <= this (Hz)

STATES <- c("W", "N", "R")
STIMS  <- c("flash", "click", "puff", "all")

# -- Per-family LMM ----------------------------------------------------------
fit_one_family <- function(dsub) {
  # Use region RE only if the family has >=2 regions; otherwise (1|region)
  # has a single level and is unestimable.
  has_multi_region <- "region" %in% names(dsub) &&
                      length(unique(dsub$region)) >= 2
  re_struct <- if (has_multi_region) "region+subject" else "subject_only"

  f <- if (has_multi_region) {
    log2_fr ~ is_responder + (1 | region) + (1 | subject)
  } else {
    log2_fr ~ is_responder + (1 | subject)
  }

  fit <- tryCatch(
    suppressWarnings(
      lmer(
        f, data = dsub, REML = TRUE,
        control = lmerControl(
          optimizer = "bobyqa",
          optCtrl   = list(maxfun = 100000)
        )
      )
    ),
    error = function(e) NULL
  )
  list(fit = fit, re_struct = re_struct)
}

run_state_stim <- function(state, stim) {
  infile <- file.path(INPUT_DIR, sprintf("baseline_fr_%s_%s.csv", state, stim))
  if (!file.exists(infile)) {
    cat(sprintf("Skipping %s %s (file not found)\n", state, stim))
    return(invisible(NULL))
  }

  cat(sprintf("\n%s -- %s\n", state, toupper(stim)))
  cat(sprintf("%s\n", strrep("-", 40)))

  d <- read.csv(infile, stringsAsFactors = FALSE)
  # Cohort: READ-TIME filter (DISCO_COHORT; see disco_cohort in config.R).
  .n0 <- nrow(d); d <- d[.dc$in_cohort_sub(d$subject, d$session), ]
  cat(sprintf("[cohort] %s  baselines: %d -> %d rows\n", .dc$COHORT, .n0, nrow(d)))
  d$subject      <- factor(d$subject)
  d$is_responder <- as.logical(d$is_responder)
  d$baseline_hz  <- as.numeric(d$baseline_hz)
  d <- d[!is.na(d$baseline_hz) & is.finite(d$baseline_hz), ]
  d$log2_fr      <- log2(pmax(d$baseline_hz, FR_FLOOR))
  if ("region" %in% names(d)) d$region <- factor(d$region)

  if (!"region" %in% names(d))
    cat("  NOTE: no 'region' column in input; falling back to subject-only RE for all families\n")

  families <- sort(unique(d$family))
  cat(sprintf("  %d families, %d clusters, %d subjects\n",
              length(families), nrow(d), length(unique(d$subject))))

  results <- data.frame(
    family       = character(),
    n_subjects   = integer(),
    n_regions    = integer(),
    n_resp       = integer(),
    n_nonresp    = integer(),
    mean_resp    = numeric(),
    mean_nonresp = numeric(),
    diff         = numeric(),
    beta         = numeric(),   # NOTE: now on log2(FR) scale
    se           = numeric(),
    t_stat       = numeric(),
    df_satt      = numeric(),
    p_raw        = numeric(),
    re_struct    = character(),
    floor_flag   = logical(),
    method       = character(),
    converged    = logical(),
    stringsAsFactors = FALSE
  )

  for (fam in families) {
    dsub <- d[d$family == fam, ]
    n_subj    <- length(unique(dsub$subject))
    n_reg     <- if ("region" %in% names(dsub)) length(unique(dsub$region)) else NA_integer_
    n_resp    <- sum(dsub$is_responder)
    n_nonresp <- sum(!dsub$is_responder)

    if (n_subj < MIN_SUBJECTS || n_resp < MIN_EACH || n_nonresp < MIN_EACH) {
      cat(sprintf("    %s: skipped (subj=%d, resp=%d, non=%d)\n",
                  fam, n_subj, n_resp, n_nonresp))
      next
    }

    # Descriptive means on the ORIGINAL Hz scale (for the table)
    mean_resp    <- mean(dsub$baseline_hz[dsub$is_responder])
    mean_nonresp <- mean(dsub$baseline_hz[!dsub$is_responder])
    floor_flag   <- (min(mean_resp, mean_nonresp) <= FLOOR_FLAG_AT)

    out <- fit_one_family(dsub)
    fit <- out$fit
    if (is.null(fit)) {
      cat(sprintf("    %s: LMM fit failed\n", fam))
      next
    }

    conv_ok <- length(fit@optinfo$conv$lme4$messages) == 0

    cf <- summary(fit)$coefficients
    coef_name <- "is_responderTRUE"
    if (!(coef_name %in% rownames(cf))) {
      cat(sprintf("    %s: coefficient '%s' not found\n", fam, coef_name))
      next
    }

    results <- rbind(results, data.frame(
      family       = fam,
      n_subjects   = n_subj,
      n_regions    = n_reg,
      n_resp       = n_resp,
      n_nonresp    = n_nonresp,
      mean_resp    = round(mean_resp, 4),
      mean_nonresp = round(mean_nonresp, 4),
      diff         = round(mean_resp - mean_nonresp, 4),
      beta         = round(cf[coef_name, "Estimate"], 4),
      se           = round(cf[coef_name, "Std. Error"], 4),
      t_stat       = round(cf[coef_name, "t value"], 3),
      df_satt      = round(cf[coef_name, "df"], 1),
      p_raw        = cf[coef_name, "Pr(>|t|)"],
      re_struct    = out$re_struct,
      floor_flag   = floor_flag,
      method       = "lmer_satterthwaite_log2",
      converged    = conv_ok,
      stringsAsFactors = FALSE
    ))
  }

  if (nrow(results) == 0) {
    cat("  No testable families.\n")
    return(invisible(NULL))
  }

  # BH-FDR across anatomical groups within this state x stimulus
  mask <- !is.na(results$p_raw)
  results$q_fdr <- NA_real_
  results$sig   <- FALSE
  results$stars <- ""

  if (sum(mask) > 0) {
    qv <- p.adjust(results$p_raw[mask], method = "BH")
    results$q_fdr[mask] <- qv
    results$sig[mask]   <- qv < ALPHA_FDR
    results$stars[mask] <- ifelse(qv < 0.001, "***",
                            ifelse(qv < 0.01, "**",
                              ifelse(qv < 0.05, "*", "")))
  }

  results <- results[order(results$p_raw), ]

  n_sig <- sum(results$sig, na.rm = TRUE)
  cat(sprintf("  %d/%d families significant (q<%.2f)\n",
              n_sig, nrow(results), ALPHA_FDR))
  if (n_sig > 0) {
    cat(sprintf("    -> %s\n",
                paste(results$family[results$sig], collapse = ", ")))
  }

  n_nonconv <- sum(!results$converged)
  if (n_nonconv > 0) {
    cat(sprintf("  WARNING: %d fits had convergence issues\n", n_nonconv))
  }
  n_subj_only <- sum(results$re_struct == "subject_only")
  if (n_subj_only > 0) {
    cat(sprintf("  Note: %d family(ies) used subject-only RE (single region in family)\n",
                n_subj_only))
  }
  n_floor <- sum(results$floor_flag, na.rm = TRUE)
  if (n_floor > 0) {
    cat(sprintf("  Note: floor_flag set on %d family(ies) (group mean <= %.2f Hz)\n",
                n_floor, FLOOR_FLAG_AT))
  }

  outfile <- file.path(OUTPUT_DIR,
                       sprintf("pvalues_baseline_%s_%s.csv", state, stim))
  write.csv(results, outfile, row.names = FALSE)
  cat(sprintf("  Saved: %s\n", outfile))
}

# -- Main loop --------------------------------------------------------------
cat(sprintf("Repo root:  %s\n", REPO_ROOT))
cat(sprintf("Input dir:  %s\n", INPUT_DIR))
cat(sprintf("Output dir: %s\n", OUTPUT_DIR))

for (state in STATES) {
  for (stim in STIMS) {
    run_state_stim(state, stim)
  }
}

cat("\nDone.\n")