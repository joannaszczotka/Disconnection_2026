# 2_responders_glmm.R  —  neuron-level responder model (3-state factor).
#
#   Primary model (one fit per region):
#       is_resp ~ state + (1 | neuron_uid) + (1 | subject)
#   with state a factor (W = reference). The N-vs-W and R-vs-W contrasts are
#   read from this single fit, so they share one wake reference and one set of
#   variance components. Each neuron contributes all of its states (up to 3 rows
#   instead of 2), which makes the (1|neuron_uid) variance better identified than
#   in a pairwise W-vs-X split.
#
# Convergence ladder, neuron-first, keeping the richest that converges:
#       (1 | neuron_uid) + (1 | subject)            <- primary
#    -> (1 | neuron_uid)
#    -> (1 | subject) + (1 | session)               <- neuron unestimable here
#    -> (1 | subject)
#    -> no RE (plain GLM)
#   `re_used` records the structure; `neuron_in_primary` flags neuron survival.
#
# Omitted contrasts are written with wake/sleep percentages and direction for bias-checks.
#
#
# Reads:  data/r_stats/neuron_responders_{flash,click,puff,all}.csv
# Writes: data/r_stats/pvalues_{stim}_neuron.csv          (figure reads this)
#         data/r_stats/omitted_bias_summary.csv           (separation cases + %s)
#         data/r_stats/sensitivity_neuron_term.csv        (with/without neuron RE)
#         data/r_stats/convergence_summary.csv            (RE-ladder + omission tally)
#
# Run:  Rscript code/analysis/2_responders_glmm.R

library(lme4)

# --- Paths ------------------------------------------------------------------
get_script_dir <- function() {
  a <- commandArgs(trailingOnly = FALSE); m <- grep("^--file=", a, value = TRUE)
  if (length(m)) dirname(normalizePath(sub("^--file=", "", m[1]))) else getwd()
}
SCRIPT_DIR  <- get_script_dir()
REPO_ROOT   <- normalizePath(file.path(SCRIPT_DIR, "..", ".."))
source(file.path(REPO_ROOT, "code", "config.R")); .dp <- disco_paths(REPO_ROOT)  # variant-aware paths
.dc <- disco_cohort(REPO_ROOT)
R_STATS_DIR <- file.path(.dp$R_STATS)
if (!dir.exists(R_STATS_DIR)) stop(sprintf("Not found: %s", R_STATS_DIR))

# --- Parameters -------------------------------------------------------------
MIN_SUBJECTS <- 3
MIN_NEURONS  <- 10
ALPHA_FDR    <- 0.05
SE_MAX       <- 25
BETA_MAX     <- 10        # |beta| above this => separation
EPS          <- 1e-6
STIM_FILES   <- c("flash", "click", "puff", "all")

RE_LADDER <- c(
  "(1 | neuron_uid) + (1 | subject)",   # primary: neuron pairing + animal
  "(1 | neuron_uid)",                   # neuron pairing only
  "(1 | subject) + (1 | session)",      # neuron unestimable -> animal/session
  "(1 | subject)"                       # -> animal only
)
NEURON_TERM <- "(1 | neuron_uid)"
FULL_RE     <- RE_LADDER[1]             # full structure = top of the ladder

ctrl <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5))

fit_glmer <- function(re, data)
  tryCatch(suppressMessages(suppressWarnings(
    glmer(as.formula(paste("is_resp ~ state +", re)), data, binomial, control = ctrl))),
    error = function(e) NULL)

fit_glm <- function(data)
  tryCatch(suppressWarnings(glm(is_resp ~ state, binomial, data)),
           error = function(e) NULL)

# coefficient for a named state term (e.g. "stateN"); works for glm and glmer
coef_term <- function(m, term) {
  cf <- tryCatch(summary(m)$coefficients, error = function(e) NULL)
  if (is.null(cf) || !(term %in% rownames(cf))) return(NULL)
  r <- cf[term, ]
  list(beta = unname(r[1]), se = unname(r[2]), z = unname(r[3]), p = unname(r[4]))
}

# a glmer fit is usable if it converged and all state coefficients have finite SE
ok_glmer <- function(m) {
  if (is.null(m)) return(FALSE)
  cf <- tryCatch(summary(m)$coefficients, error = function(e) NULL)
  if (is.null(cf)) return(FALSE)
  st <- grep("^state", rownames(cf), value = TRUE)
  length(st) > 0 && is.null(m@optinfo$conv$lme4$messages) && all(is.finite(cf[st, "Std. Error"]))
}

neuron_in <- function(re) grepl("neuron_uid", re, fixed = TRUE)

# per-contrast separation: a state's %resp at the 0/100 boundary, or a degenerate coefficient
is_sep_contrast <- function(wpct, spct, cc) {
  if (wpct %in% c(0, 100) || spct %in% c(0, 100)) return(TRUE)
  if (is.null(cc)) return(TRUE)
  !is.finite(cc$se) || abs(cc$beta) > BETA_MAX || cc$se > SE_MAX
}

omit_row <- function(stim, reg, ctr, n_w, n_s, wpct, spct, reason)
  data.frame(stimulus = stim, region = reg, contrast = ctr,
             n_wake = n_w, n_sleep = n_s,
             wake_pct = round(wpct, 1), sleep_pct = round(spct, 1),
             diff_pct = round(spct - wpct, 1),
             direction = ifelse(spct < wpct, "suppressed (understates)", "increased"),
             reason = reason, stringsAsFactors = FALSE)

omitted  <- data.frame()
sens_all <- data.frame()
all_res  <- data.frame()   # accumulate per-stimulus results for the summary

# --- Per-stimulus loop ------------------------------------------------------
for (stim in STIM_FILES) {
  infile <- file.path(R_STATS_DIR, paste0("neuron_responders_", stim, ".csv"))
  if (!file.exists(infile)) { cat(sprintf("skip %s (no file)\n", stim)); next }

  cat(sprintf("\n========== %s ==========\n", toupper(stim)))
  d <- read.csv(infile, stringsAsFactors = FALSE)
  # Cohort: READ-TIME filter (DISCO_COHORT; see disco_cohort in config.R).
  .n0 <- nrow(d); d <- d[.dc$in_cohort_sub(d$subject, d$session), ]
  cat(sprintf("[cohort] %s  responders: %d -> %d rows\n", .dc$COHORT, .n0, nrow(d)))
  d$state      <- factor(d$state, levels = c("W", "N", "R"))
  d$subject    <- factor(d$subject)
  d$session    <- factor(d$session)
  d$neuron_uid <- factor(d$neuron_uid)

  results <- list()
  for (reg in sort(unique(d$region))) {
    dreg <- d[d$region == reg, ]
    n_w  <- sum(dreg$state == "W")
    if (nlevels(droplevels(dreg$subject)) < MIN_SUBJECTS || n_w < MIN_NEURONS) next
    wake_pct <- 100 * mean(dreg$is_resp[dreg$state == "W"])

    # adequately-sampled sleep states
    adq <- c("N", "R")[c(sum(dreg$state == "N"), sum(dreg$state == "R")) >= MIN_NEURONS]
    if (!length(adq)) next

    # pre-screen complete separation (state at 0/100%): omit before fitting
    keep_ss <- character(0)
    for (ss in adq) {
      spct <- 100 * mean(dreg$is_resp[dreg$state == ss])
      if (wake_pct %in% c(0, 100) || spct %in% c(0, 100)) {
        cat(sprintf("  OMIT %-6s %s  (separation: %.0f%% -> %.0f%%)\n", reg, paste(ss, "vs W"), wake_pct, spct))
        omitted <- rbind(omitted, omit_row(stim, reg, paste(ss, "vs W"),
                                           n_w, sum(dreg$state == ss), wake_pct, spct,
                                           "separation (state at 0/100%)"))
      } else keep_ss <- c(keep_ss, ss)
    }
    if (!length(keep_ss)) next

    # subset to W + kept sleep states; W is the reference level
    dsub <- dreg[dreg$state %in% c("W", keep_ss), ]
    for (v in c("subject", "session", "neuron_uid")) dsub[[v]] <- droplevels(dsub[[v]])
    dsub$state <- factor(as.character(dsub$state), levels = c("W", keep_ss))

    # one fit for the region via the neuron-first ladder
    m <- NULL; re_used <- NA; fit_method <- "GLMM"
    for (re in RE_LADDER) { cand <- fit_glmer(re, dsub); if (ok_glmer(cand)) { m <- cand; re_used <- re; break } }
    if (is.null(m)) {
      g <- fit_glm(dsub)
      if (is.null(g)) { cat(sprintf("  %-6s no model converged\n", reg)); next }
      m <- g; re_used <- "none (GLM)"; fit_method <- "GLM"
    }
    neuron_primary <- neuron_in(re_used)

    # counterpart model for the neuron-term sensitivity
    alt_re <- if (neuron_primary) "(1 | subject)"
              else if (identical(re_used, "none (GLM)")) NEURON_TERM
              else paste(re_used, "+", NEURON_TERM)
    m_alt <- fit_glmer(alt_re, dsub)

    # extract each kept contrast from the shared fit
    for (ss in keep_ss) {
      term <- paste0("state", ss)
      cc   <- coef_term(m, term)
      spct <- 100 * mean(dsub$is_resp[dsub$state == ss])
      ctr  <- paste(ss, "vs W")

      if (is_sep_contrast(wake_pct, spct, cc)) {   # quasi-separation past the pre-screen
        cat(sprintf("  OMIT %-6s %s  (degenerate after fit)\n", reg, ctr))
        omitted <- rbind(omitted, omit_row(stim, reg, ctr, n_w, sum(dsub$state == ss),
                                           wake_pct, spct, "separation (RE removal did not help)"))
        next
      }
      n_s   <- sum(dsub$state == ss)
      c_alt <- coef_term(m_alt, term)
      beta_alt <- if (is.null(c_alt)) NA_real_ else c_alt$beta
      p_alt    <- if (is.null(c_alt)) NA_real_ else c_alt$p
      beta_with    <- if (neuron_primary) cc$beta  else beta_alt
      beta_without <- if (neuron_primary) beta_alt else cc$beta
      dbeta_neuron <- beta_with - beta_without

      results[[length(results) + 1L]] <- data.frame(
        region = reg, contrast = ctr,
        n_subjects = nlevels(dsub$subject), n_wake = n_w, n_sleep = n_s,
        n_states = nlevels(dsub$state),
        mean_wake_pct = round(wake_pct, 2), mean_sleep_pct = round(spct, 2),
        diff_pct = round(spct - wake_pct, 2),
        beta = round(cc$beta, 4), se = round(cc$se, 4), z = round(cc$z, 3), p_raw = cc$p,
        neuron_in_primary = neuron_primary, dbeta_neuron = round(dbeta_neuron, 4),
        re_used = re_used, fit_method = fit_method,
        singular = if (inherits(m, "glmerMod")) isSingular(m) else NA,
        method = "neuron_binomial", stringsAsFactors = FALSE)

      sens_all <- rbind(sens_all, data.frame(
        stimulus = stim, region = reg, contrast = ctr,
        neuron_in_primary = neuron_primary,
        beta_with = beta_with, beta_without = beta_without, dbeta = dbeta_neuron,
        p = cc$p, p_alt = p_alt, stringsAsFactors = FALSE))
    }
  }

  if (!length(results)) { cat("  no testable regions\n"); next }
  res <- do.call(rbind, results)

  res$q_fdr <- NA_real_; res$sig <- FALSE; res$stars <- ""
  for (ct in c("N vs W", "R vs W")) {
    mk <- res$contrast == ct & !is.na(res$p_raw); if (!any(mk)) next
    q <- p.adjust(res$p_raw[mk], method = "BH")
    res$q_fdr[mk] <- q; res$sig[mk] <- q < ALPHA_FDR
    res$stars[mk] <- ifelse(q < .001, "***", ifelse(q < .01, "**", ifelse(q < .05, "*", "")))
  }
  res <- res[order(res$contrast, res$q_fdr, res$p_raw), ]

  for (ct in c("N vs W", "R vs W")) {
    s <- res[res$contrast == ct, ]
    if (!nrow(s)) next
    cat(sprintf("  %s: %d/%d sig (q<%.2f) | %s\n", ct, sum(s$sig, na.rm = TRUE), nrow(s),
                ALPHA_FDR, paste(names(table(s$re_used)), table(s$re_used), sep = "x", collapse = ", ")))
  }
  out <- file.path(R_STATS_DIR, paste0("pvalues_", stim, "_neuron.csv"))
  write.csv(res, out, row.names = FALSE); cat(sprintf("  saved: %s\n", out))

  res$stimulus <- stim                 # tag for the overall convergence summary
  all_res <- rbind(all_res, res)
}

# --- Omitted (separation) bias summary --------------------------------------
if (nrow(omitted)) {
  write.csv(omitted, file.path(R_STATS_DIR, "omitted_bias_summary.csv"), row.names = FALSE)
  cat(sprintf("\nomitted %d contrast(s) for separation -> omitted_bias_summary.csv\n", nrow(omitted)))
  cat(sprintf("  direction: %d suppressed (understate effect), %d increased\n",
              sum(grepl("suppressed", omitted$direction)), sum(grepl("increased", omitted$direction))))
  print(omitted[, c("stimulus", "region", "contrast", "wake_pct", "sleep_pct")], row.names = FALSE)
} else cat("\nno contrasts omitted.\n")

# --- Convergence / RE-ladder + omission summary -----------------------------
# Written here, in the same run that fits the models, from the quantities lme4
# already produced (re_used / fit_method / singular) plus the omitted table.
summarise_conv <- function(res_df, omit_df, label) {
  n_fit <- nrow(res_df)
  data.frame(
    stimulus            = label,
    attempted           = n_fit + nrow(omit_df),      # contrasts past screening
    estimated           = n_fit,
    full_RE_structure   = sum(res_df$re_used == FULL_RE),
    stepped_down_ladder = n_fit - sum(res_df$re_used == FULL_RE),
    fell_to_GLM         = sum(res_df$fit_method == "GLM"),
    singular_glmer_fits = sum(res_df$singular %in% TRUE),  # NA (GLM rows) not counted
    omitted_separation  = nrow(omit_df),
    stringsAsFactors = FALSE)
}

conv <- data.frame()
for (stim in STIM_FILES) {
  rr <- all_res[all_res$stimulus == stim, , drop = FALSE]
  oo <- if (nrow(omitted)) omitted[omitted$stimulus == stim, , drop = FALSE] else omitted
  if (nrow(rr) == 0 && nrow(oo) == 0) next
  conv <- rbind(conv, summarise_conv(rr, oo, stim))
}
if (nrow(all_res)) conv <- rbind(conv, summarise_conv(all_res, omitted, "ALL"))

if (nrow(conv)) {
  write.csv(conv, file.path(R_STATS_DIR, "convergence_summary.csv"), row.names = FALSE)
  cat("\n===== convergence / omission summary =====\n")
  print(conv, row.names = FALSE)
  cat("\nRE structure used (all stimuli):\n"); print(table(all_res$re_used))
  cat(sprintf("saved: %s\n", file.path(R_STATS_DIR, "convergence_summary.csv")))
}

# --- Sensitivity: impact of the (1|neuron_uid) term -------------------------
write.csv(sens_all, file.path(R_STATS_DIR, "sensitivity_neuron_term.csv"), row.names = FALSE)
both <- sens_all[is.finite(sens_all$beta_with) & is.finite(sens_all$beta_without), ]
cat("\n===== neuron-term impact (with vs without (1|neuron_uid)) =====\n")
cat(sprintf("  neuron term retained in PRIMARY model: %d of %d contrasts\n",
            sum(sens_all$neuron_in_primary), nrow(sens_all)))
if (nrow(both)) {
  cat(sprintf("  both versions fit for %d contrasts; |with - without| median %.4f, max %.4f\n",
              nrow(both), median(abs(both$dbeta)), max(abs(both$dbeta))))
  cat(sprintf("  raw-p (0.05) significance flips with vs without: %d of %d\n",
              sum((both$p < .05) != (both$p_alt < .05)), nrow(both)))
  big <- both[abs(both$dbeta) > 0.1, ]
  if (nrow(big)) { cat("  |with - without| > 0.1 log-odds:\n")
    print(big[, c("stimulus", "region", "contrast", "beta_with", "beta_without", "dbeta")], row.names = FALSE)
  } else cat("  no contrast moved by > 0.1 log-odds when toggling the neuron term.\n")
}
cat("\ndone.\n")