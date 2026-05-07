# run_baseline_lmm.R
#
# Linear mixed-effects model comparing baseline firing rate between
# sensory-responsive and non-responsive clusters, separately within each
# anatomical family and each state x stimulus condition.
#
# Model: baseline_hz ~ is_responder + (1 | subject)
#   - REML estimation, bobyqa optimizer (lme4)
#   - Satterthwaite degrees of freedom (lmerTest)
#   - BH-FDR correction across families within each state x stimulus file
#
# Inputs:  data/r_stats/baseline/baseline_fr_{state}_{stim}.csv
# Outputs: data/r_stats/baseline/pvalues_baseline_{state}_{stim}.csv
#
# Usage from repo root:
#   Rscript code/analysis/run_baseline_lmm.R

suppressPackageStartupMessages({
  library(lme4)
  library(lmerTest)
})

# ── Paths: auto-detect repo root from script location ──────────────────────
script_path <- tryCatch(
  normalizePath(sub("--file=", "", commandArgs(trailingOnly = FALSE)[
    grep("--file=", commandArgs(trailingOnly = FALSE))
  ])),
  error = function(e) NA
)
if (is.na(script_path) || length(script_path) == 0) {
  # Interactive fallback: assume cwd is somewhere in the repo
  REPO_ROOT <- normalizePath(".")
} else {
  REPO_ROOT <- normalizePath(file.path(dirname(script_path), "..", ".."))
}

INPUT_DIR  <- file.path(REPO_ROOT, "data", "r_stats", "baseline")
OUTPUT_DIR <- INPUT_DIR
dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)

# ── Parameters ──────────────────────────────────────────────────────────────
MIN_SUBJECTS <- 3
MIN_EACH     <- 5      # min responders and min non-responders per family
ALPHA_FDR    <- 0.05

STATES <- c("W", "N", "R")
STIMS  <- c("flash", "click", "puff", "all")

# ── Per-file LMM ────────────────────────────────────────────────────────────
fit_one_family <- function(dsub) {
  fit <- tryCatch(
    suppressWarnings(
      lmer(
        baseline_hz ~ is_responder + (1 | subject),
        data    = dsub,
        REML    = TRUE,
        control = lmerControl(
          optimizer = "bobyqa",
          optCtrl   = list(maxfun = 100000)
        )
      )
    ),
    error = function(e) NULL
  )
  fit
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
  d$subject      <- factor(d$subject)
  d$is_responder <- as.logical(d$is_responder)
  d$baseline_hz  <- as.numeric(d$baseline_hz)
  d <- d[!is.na(d$baseline_hz) & is.finite(d$baseline_hz), ]

  families <- sort(unique(d$family))
  cat(sprintf("  %d families, %d clusters, %d subjects\n",
              length(families), nrow(d), length(unique(d$subject))))

  results <- data.frame(
    family       = character(),
    n_subjects   = integer(),
    n_resp       = integer(),
    n_nonresp    = integer(),
    mean_resp    = numeric(),
    mean_nonresp = numeric(),
    diff         = numeric(),
    beta         = numeric(),
    se           = numeric(),
    t_stat       = numeric(),
    df_satt      = numeric(),
    p_raw        = numeric(),
    method       = character(),
    converged    = logical(),
    stringsAsFactors = FALSE
  )

  for (fam in families) {
    dsub <- d[d$family == fam, ]
    n_subj    <- length(unique(dsub$subject))
    n_resp    <- sum(dsub$is_responder)
    n_nonresp <- sum(!dsub$is_responder)

    if (n_subj < MIN_SUBJECTS || n_resp < MIN_EACH || n_nonresp < MIN_EACH) {
      cat(sprintf("    %s: skipped (subj=%d, resp=%d, non=%d)\n",
                  fam, n_subj, n_resp, n_nonresp))
      next
    }

    mean_resp    <- mean(dsub$baseline_hz[dsub$is_responder])
    mean_nonresp <- mean(dsub$baseline_hz[!dsub$is_responder])

    fit <- fit_one_family(dsub)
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
      method       = "lmer_satterthwaite",
      converged    = conv_ok,
      stringsAsFactors = FALSE
    ))
  }

  if (nrow(results) == 0) {
    cat("  No testable families.\n")
    return(invisible(NULL))
  }

  # BH-FDR across families within this state x stimulus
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

  outfile <- file.path(OUTPUT_DIR,
                       sprintf("pvalues_baseline_%s_%s.csv", state, stim))
  write.csv(results, outfile, row.names = FALSE)
  cat(sprintf("  Saved: %s\n", outfile))
}

# ── Main loop ──────────────────────────────────────────────────────────────
cat(sprintf("Repo root:  %s\n", REPO_ROOT))
cat(sprintf("Input dir:  %s\n", INPUT_DIR))
cat(sprintf("Output dir: %s\n", OUTPUT_DIR))

for (state in STATES) {
  for (stim in STIMS) {
    run_state_stim(state, stim)
  }
}

cat("\nDone.\n")