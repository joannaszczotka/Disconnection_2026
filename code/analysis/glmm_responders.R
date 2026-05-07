# glmm_responders.R
#
# Region-level binomial GLMM analysis of stimulus-evoked responder rates
# across brain states (Wake, NREM, REM).
#
# Model: cbind(n_resp, n_fail) ~ is_sleep + (1 | subject)
#        family = binomial(link = "logit")
#        optimizer = bobyqa (lme4)
#
# For each stimulus modality, fits one GLMM per region × contrast (NREM vs Wake,
# REM vs Wake), drops fits that fail to converge or produce implausible standard
# errors, applies BH-FDR correction across the surviving tests within each
# contrast, and writes results to data/r_stats/pvalues_{stim}.csv.
#
# Inputs:
#     data/r_stats/session_counts_{flash,click,puff,all}.csv
#         Produced by code/preprocessing/export_session_counts.py
#
# Outputs:
#     data/r_stats/pvalues_{flash,click,puff,all}.csv
#     data/r_stats/dropped_fits_log.csv
#
# Run with: Rscript code/analysis/glmm_responders.R

library(lme4)

# ─── Paths ─────────────────────────────────────────────────────────────────
# Resolve repo root from the script's location (works when run via Rscript).
get_script_dir <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  match <- grep("^--file=", args, value = TRUE)
  if (length(match) > 0) {
    return(dirname(normalizePath(sub("^--file=", "", match[1]))))
  }
  # Fallback for interactive sessions
  return(getwd())
}

SCRIPT_DIR <- get_script_dir()
REPO_ROOT  <- normalizePath(file.path(SCRIPT_DIR, "..", ".."))
R_STATS_DIR <- file.path(REPO_ROOT, "data", "r_stats")

if (!dir.exists(R_STATS_DIR)) {
  stop(sprintf("Directory not found: %s\n  Run export_session_counts.py first.",
               R_STATS_DIR))
}

# ─── Parameters ────────────────────────────────────────────────────────────
MIN_SUBJECTS <- 3
MIN_SESSIONS <- 3
MIN_NEURONS  <- 10
ALPHA_FDR    <- 0.05
STIM_FILES   <- c("flash", "click", "puff", "all")

# Track all dropped fits across stimuli for global log
all_dropped <- data.frame(
  stimulus = character(), region = character(), contrast = character(),
  n_subjects = integer(), total_neurons = integer(),
  reason = character(), stringsAsFactors = FALSE
)

# ─── Per-stimulus loop ─────────────────────────────────────────────────────
for (stim in STIM_FILES) {

  infile <- file.path(R_STATS_DIR, paste0("session_counts_", stim, ".csv"))
  if (!file.exists(infile)) {
    cat(sprintf("Skipping %s (file not found)\n", stim))
    next
  }

  cat(sprintf("\n══════════════════════════════════════\n"))
  cat(sprintf("  %s\n", toupper(stim)))
  cat(sprintf("══════════════════════════════════════\n"))

  d <- read.csv(infile, stringsAsFactors = FALSE)
  d$state   <- factor(d$state, levels = c("W", "N", "R"))
  d$subject <- factor(d$subject)

  regions <- sort(unique(d$region))
  cat(sprintf("  %d regions, %d sessions, %d subjects\n",
              length(regions),
              length(unique(d$session)),
              length(unique(d$subject))))

  results <- data.frame(
    region        = character(),
    contrast      = character(),
    n_subjects    = integer(),
    n_wake        = integer(),
    n_sleep       = integer(),
    total_neurons = integer(),
    mean_wake_pct  = numeric(),
    mean_sleep_pct = numeric(),
    diff_pct      = numeric(),
    beta          = numeric(),
    se            = numeric(),
    z             = numeric(),
    p_raw         = numeric(),
    method        = character(),
    converged     = logical(),
    stringsAsFactors = FALSE
  )

  for (reg in regions) {
    for (sleep_state in c("N", "R")) {

      dsub <- d[d$region == reg & d$state %in% c("W", sleep_state), ]
      n_subj    <- length(unique(dsub$subject))
      n_w       <- sum(dsub$state == "W")
      n_s       <- sum(dsub$state == sleep_state)
      n_neurons <- sum(dsub$n_total)

      if (n_subj < MIN_SUBJECTS || n_w < MIN_SESSIONS ||
          n_s < MIN_SESSIONS   || n_neurons < MIN_NEURONS) {
        next
      }

      dsub$is_sleep <- ifelse(dsub$state == sleep_state, 1, 0)

      wake_pct  <- with(dsub[dsub$state == "W", ],
                        100 * sum(n_resp) / sum(n_total))
      sleep_pct <- with(dsub[dsub$state == sleep_state, ],
                        100 * sum(n_resp) / sum(n_total))

      # Try fitting; on warning, retry with more iterations
      fit <- tryCatch({
        glmer(
          cbind(n_resp, n_fail) ~ is_sleep + (1 | subject),
          data = dsub,
          family = binomial(link = "logit"),
          control = glmerControl(optimizer = "bobyqa",
                                 optCtrl = list(maxfun = 50000))
        )
      }, error = function(e) NULL, warning = function(w) {
        tryCatch(
          suppressWarnings(
            glmer(
              cbind(n_resp, n_fail) ~ is_sleep + (1 | subject),
              data = dsub,
              family = binomial(link = "logit"),
              control = glmerControl(optimizer = "bobyqa",
                                     optCtrl = list(maxfun = 100000))
            )
          ),
          error = function(e) NULL
        )
      })

      if (is.null(fit)) {
        cat(sprintf("    %s %s vs W: GLMM failed entirely\n",
                    reg, sleep_state))
        next
      }

      conv_ok <- length(fit@optinfo$conv$lme4$messages) == 0

      cf <- summary(fit)$coefficients
      if (!("is_sleep" %in% rownames(cf))) next

      beta <- cf["is_sleep", "Estimate"]
      se   <- cf["is_sleep", "Std. Error"]
      z    <- cf["is_sleep", "z value"]
      p    <- cf["is_sleep", "Pr(>|z|)"]

      # Flag implausible-SE fits as non-converged even if lme4 didn't warn
      # (boundary fits can slip through cleanly).
      if (!is.finite(se) || se < 0.01) {
        conv_ok <- FALSE
      }

      results <- rbind(results, data.frame(
        region        = reg,
        contrast      = paste0(sleep_state, " vs W"),
        n_subjects    = n_subj,
        n_wake        = n_w,
        n_sleep       = n_s,
        total_neurons = n_neurons,
        mean_wake_pct  = round(wake_pct, 2),
        mean_sleep_pct = round(sleep_pct, 2),
        diff_pct      = round(sleep_pct - wake_pct, 2),
        beta          = round(beta, 4),
        se            = round(se, 4),
        z             = round(z, 3),
        p_raw         = p,
        method        = "binomial_GLMM",
        converged     = conv_ok,
        stringsAsFactors = FALSE
      ))
    }
  }

  if (nrow(results) == 0) {
    cat("  No testable regions.\n")
    next
  }

  # ─── Drop non-converged fits BEFORE FDR correction ────────────────────
  n_before <- nrow(results)
  bad <- !results$converged
  if (any(bad)) {
    cat(sprintf("\n  Dropping %d non-converged fits:\n", sum(bad)))
    for (i in which(bad)) {
      reason_str <- if (is.finite(results$se[i]) && results$se[i] >= 0.01) {
        "lme4 convergence warning"
      } else {
        sprintf("implausible SE (%.4f)", results$se[i])
      }
      cat(sprintf("    - %s %s (n_subj=%d, n_neurons=%d, SE=%.4f)\n",
                  results$region[i], results$contrast[i],
                  results$n_subjects[i], results$total_neurons[i],
                  results$se[i]))
      all_dropped <- rbind(all_dropped, data.frame(
        stimulus      = stim,
        region        = results$region[i],
        contrast      = results$contrast[i],
        n_subjects    = results$n_subjects[i],
        total_neurons = results$total_neurons[i],
        reason        = reason_str,
        stringsAsFactors = FALSE
      ))
    }
    results <- results[!bad, ]
    cat(sprintf("  Kept: %d / %d fits\n", nrow(results), n_before))
  } else {
    cat("  All fits converged cleanly.\n")
  }

  # ─── BH-FDR per contrast ──────────────────────────────────────────────
  results$q_fdr <- NA_real_
  results$sig   <- FALSE
  results$stars <- ""

  for (ct in c("N vs W", "R vs W")) {
    mask <- results$contrast == ct & !is.na(results$p_raw)
    if (sum(mask) == 0) next

    qvals <- p.adjust(results$p_raw[mask], method = "BH")
    results$q_fdr[mask] <- qvals
    results$sig[mask]   <- qvals < ALPHA_FDR
    results$stars[mask] <- ifelse(qvals < 0.001, "***",
                            ifelse(qvals < 0.01, "**",
                            ifelse(qvals < 0.05, "*", "")))
  }

  # Sort within each contrast by q ascending (most significant first)
  results <- results[order(results$contrast, results$q_fdr, results$p_raw), ]

  for (ct in c("N vs W", "R vs W")) {
    sub <- results[results$contrast == ct, ]
    n_sig <- sum(sub$sig, na.rm = TRUE)
    cat(sprintf("  %s: %d/%d significant (q<%.2f)\n",
                ct, n_sig, nrow(sub), ALPHA_FDR))
    if (n_sig > 0) {
      cat(sprintf("    → %s\n", paste(sub$region[sub$sig], collapse = ", ")))
    }
  }

  outfile <- file.path(R_STATS_DIR, paste0("pvalues_", stim, ".csv"))
  write.csv(results, outfile, row.names = FALSE)
  cat(sprintf("  Saved: %s\n", outfile))
}

# ─── Save dropped-fits log ─────────────────────────────────────────────────
dropped_outpath <- file.path(R_STATS_DIR, "dropped_fits_log.csv")
if (nrow(all_dropped) > 0) {
  write.csv(all_dropped, dropped_outpath, row.names = FALSE)
  cat(sprintf("\nDropped-fits log: %s (%d total)\n",
              dropped_outpath, nrow(all_dropped)))
} else {
  cat("\nNo fits dropped — everything converged.\n")
}

cat("\nDone.\n")