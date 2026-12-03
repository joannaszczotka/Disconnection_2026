#!/usr/bin/env Rscript
# ============================================================================
# Arousal-INCLUSION models (Reviewer 1, pt 5) -- binomial GLMMs
#
# The reviewer's objection is that the published analyses define their dataset by the
# trial OUTCOME: arousing trials are excluded, and arousal is far commoner in NREM than
# in REM, so the two states are not selected the same way. Two models answer it.
#
#   M1  is_resp ~ state + arousal + stimulus + <RE>     cortex, NREM/REM, neuron level
#       Model arousing and non-arousing trials TOGETHER, with arousal as a covariate,
#       instead of defining the dataset by the outcome. Does the state effect survive?
#
#   M2  trunc   ~ arousal + pre_off_frac + stimulus + <RE>    NREM trials, trial level
#       Is the evoked response on arousing trials less likely to be cut short by an
#       evoked OFF, once pre-stimulus OFF occupancy and modality are controlled?
#
# WHY GLMM AND NOT GEE. Both were originally fitted with statsmodels GEE inside the
# figure cell. 1_arousal_glmm.R line 2 records that table S2's arousal-rate analysis was
# itself migrated from a GEE to a binomial GLMM, and nothing in code/analysis/ fits a GEE
# any more. A GEE here would put MARGINAL (population-averaged) odds ratios in the same
# manuscript as the SUBJECT-SPECIFIC ones in tables S2 and S11, both printed as "odds
# ratio" while estimating different quantities. The GLMM ORs sit further from 1 than the
# GEE ones did; direction and significance are expected to hold, the numbers are not.
#
# RANDOM EFFECTS, and why a ladder. M1 scores the SAME neuron in both states and in both
# arousal conditions, so (1 | neuron_uid) is the pairing the model exists to respect, and
# (1 | subject) carries the animal. That is 2_responders_glmm.R's primary structure and
# this reuses its ladder verbatim, stepping down only when a fit fails to converge --
# which is reported per model rather than hidden.
#
# ONE SCRIPT, ONE FAMILY. M1 and M2 differ in granularity (neuron vs trial) but answer one
# reviewer point, so they are fitted together and BH-corrected together. 12_fig5_mechanism
# _lmm.R sets the precedent: eight models over different outcomes and different data in
# one file, one CSV, one table.
#
# Reads:  data/r_stats/arousal_inclusion_responders.csv
#         data/r_stats/arousal_inclusion_truncation.csv
#           (both from code/preprocessing/export_arousal_inclusion.py, which applies
#            select_cohort and DISCO_VARIANT=arousal)
# Writes: data/r_stats/arousal_inclusion.csv
#
# RUN
#   DISCO_ARTIFACT=masked DISCO_COHORT=standard \
#     python code/preprocessing/export_arousal_inclusion.py
#   DISCO_ARTIFACT=masked Rscript code/analysis/19_arousal_inclusion_glmm.R
# ============================================================================
suppressPackageStartupMessages({
  library(lme4)
})

# ---- paths: honour DISCO_ARTIFACT the same way the other scripts do ---------
artifact <- Sys.getenv("DISCO_ARTIFACT", "masked")
args <- commandArgs(trailingOnly = FALSE)
script <- sub("^--file=", "", args[grep("^--file=", args)])
# braces, not a bare newline before `else`: at top level R parses the if-expression as
# complete at the end of the line and then chokes on a stray `else`.
root <- if (length(script)) {
  normalizePath(file.path(dirname(script), "..", ".."))
} else {
  normalizePath(".")
}
# THE VARIANT REDIRECTS THE PATHS. config puts R_STATS at
#   data/r_stats/<variant>/artifact_<x>   when DISCO_VARIANT != "main"
# and these inputs are written by export_arousal_inclusion.py under DISCO_VARIANT=arousal,
# which is the variant that keeps the arousal trials at all. Reading the main directory
# would either fail or, worse, pick up a stale main-variant file.
variant <- Sys.getenv("DISCO_VARIANT", "arousal")
parts <- c(root, "data", "r_stats")
if (variant != "main") parts <- c(parts, variant)
if (artifact != "raw") parts <- c(parts, paste0("artifact_", artifact))
R_STATS_DIR <- normalizePath(do.call(file.path, as.list(parts)), mustWork = TRUE)
cat(sprintf("variant=%s artifact=%s  r_stats=%s\n", variant, artifact, R_STATS_DIR))

ctrl <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5))

# 2_responders_glmm.R's ladder, verbatim: neuron pairing first, animal as the fallback.
RE_LADDER_NEURON <- c(
  "(1 | neuron_uid) + (1 | subject)",
  "(1 | neuron_uid)",
  "(1 | subject) + (1 | session)",
  "(1 | subject)"
)
# M2 is one row per TRIAL, so there is no neuron to pair on.
RE_LADDER_TRIAL <- c(
  "(1 | subject) + (1 | session)",
  "(1 | subject)"
)

ok_fit <- function(m) {
  if (is.null(m)) return(FALSE)
  se <- sqrt(diag(as.matrix(vcov(m))))
  all(is.finite(se)) && length(m@optinfo$conv$lme4$messages) == 0
}

fit_ladder <- function(fixed, ladder, data, label) {
  for (re in ladder) {
    f <- as.formula(paste(fixed, "+", re))
    m <- tryCatch(suppressMessages(suppressWarnings(
      glmer(f, data = data, family = binomial(link = "logit"), control = ctrl))),
      error = function(e) NULL)
    if (ok_fit(m)) {
      if (!identical(re, ladder[1]))
        cat(sprintf("  %s: stepped DOWN the RE ladder to %s\n", label, re))
      return(list(fit = m, re = re))
    }
  }
  stop(sprintf("%s: no random-effects structure converged", label))
}

tidy_terms <- function(m, model, outcome, re, keep) {
  s <- summary(m)$coefficients
  rn <- rownames(s)
  rn <- rn[rn %in% keep]
  if (!length(rn)) stop(sprintf("%s: none of the requested terms are in the fit", model))
  ci <- tryCatch(suppressMessages(confint(m, parm = rn, method = "Wald")),
                 error = function(e) matrix(NA_real_, length(rn), 2,
                                            dimnames = list(rn, c("2.5 %", "97.5 %"))))
  data.frame(
    model = model, outcome = outcome, term = rn,
    estimate = s[rn, "Estimate"], se = s[rn, "Std. Error"],
    z = s[rn, "z value"], p = s[rn, "Pr(>|z|)"],
    OR = exp(s[rn, "Estimate"]),
    OR_low = exp(ci[rn, 1]), OR_high = exp(ci[rn, 2]),
    re_struct = re, stringsAsFactors = FALSE)
}

# ---- M1 · responder ~ state + arousal + stimulus ---------------------------
d1 <- read.csv(file.path(R_STATS_DIR, "arousal_inclusion_responders.csv"),
               stringsAsFactors = FALSE)
d1$state <- factor(d1$state, levels = c("N", "R"))          # NREM is the reference
d1$stimulus <- factor(d1$stimulus)
d1$arousal <- as.integer(d1$arousal)
cat(sprintf("\nM1  %s rows | %d neurons | %d animals | arousal rows %.1f%%\n",
            format(nrow(d1), big.mark = ","), length(unique(d1$neuron_uid)),
            length(unique(d1$subject)), 100 * mean(d1$arousal)))
f1 <- fit_ladder("is_resp ~ state + arousal + stimulus", RE_LADDER_NEURON, d1, "M1")
keep1 <- c("stateR", "arousal", grep("^stimulus", rownames(summary(f1$fit)$coefficients),
                                     value = TRUE))
r1 <- tidy_terms(f1$fit, "M1 responder ~ state + arousal + stimulus",
                 "is_responder", f1$re, keep1)
r1$n <- nrow(d1); r1$n_subjects <- length(unique(d1$subject))
r1$n_neurons <- length(unique(d1$neuron_uid))

# ---- M2 · truncation ~ arousal + pre-stimulus OFF + stimulus ---------------
d2 <- read.csv(file.path(R_STATS_DIR, "arousal_inclusion_truncation.csv"),
               stringsAsFactors = FALSE)
d2$stimulus <- factor(d2$stimulus)
d2$arousal <- as.integer(d2$arousal)
cat(sprintf("\nM2  %s NREM trials | %d animals | arousing %.1f%% | truncated %.1f%%\n",
            format(nrow(d2), big.mark = ","), length(unique(d2$subject)),
            100 * mean(d2$arousal), 100 * mean(d2$trunc)))
f2 <- fit_ladder("trunc ~ arousal + pre_off_frac + stimulus", RE_LADDER_TRIAL, d2, "M2")
keep2 <- c("arousal", "pre_off_frac",
           grep("^stimulus", rownames(summary(f2$fit)$coefficients), value = TRUE))
r2 <- tidy_terms(f2$fit, "M2 truncated ~ arousal + pre-stim OFF + stimulus",
                 "post_has_trunc_off", f2$re, keep2)
r2$n <- nrow(d2); r2$n_subjects <- length(unique(d2$subject)); r2$n_neurons <- NA_integer_

# ---- one BH family across both models --------------------------------------
# M1 and M2 answer ONE reviewer point, so they are corrected together. The stimulus
# contrasts are nuisance controls, not claims, so they are reported but left OUT of the
# family -- correcting over them would dilute the two terms the point actually rests on.
res <- rbind(r1, r2)
res$in_family <- res$term %in% c("stateR", "arousal", "pre_off_frac")
res$p_bh <- NA_real_
res$p_bh[res$in_family] <- p.adjust(res$p[res$in_family], method = "BH")
res$artifact <- artifact
res$cohort <- Sys.getenv("DISCO_COHORT", "standard")
res$variant <- variant

out <- file.path(R_STATS_DIR, "arousal_inclusion.csv")
write.csv(res, out, row.names = FALSE)
cat(sprintf("\nsaved: %s\n\n", out))
print(res[, c("model", "term", "OR", "OR_low", "OR_high", "p", "p_bh", "re_struct")],
      row.names = FALSE, digits = 3)
