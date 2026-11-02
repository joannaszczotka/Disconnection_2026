# 12_fig5_mechanism_lmm.R
#
# Fig 5: the six single-trial claims of the "intrinsic bistability / intrinsic crowding"
# paragraph, as mixed models rather than per-animal rank tests.
#
#   NREM, OFF timing   M1  tau_ms   ~ off_onset_ms      how long the pattern lasts
#                      M2  reach_bs ~ off_onset_ms      how far it spreads
#   REM, crowding      M3  tau_ms   ~ frac50
#                      M4  reach_bs ~ frac50
#   arousal            M5  aroused  ~ swa_log     (N)   binomial
#                      M6  aroused  ~ pre_rate_hz (R)   binomial
#
# Mean cosine over a fixed 0-200 ms window is NOT modelled: persistence is the claim the
# text makes, tau expresses it, and a window mean cannot. cos_win stays in the staged CSVs
# for inspection but is deliberately absent from the models and the table.
#
# Random structure follows 9_cosinesimilarity_lmm.R: subject -> session -> sep -> region,
# with the same convergence ladder (drop region, then sep, then session) when singular.
# Predictors are z-scored WITHIN SUBJECT so the fixed effect is a within-animal slope and
# is not carried by between-animal differences in OFF timing or baseline crowding.
#
# Inputs : data/r_stats/fig5/inputs/*.csv   (code/preprocessing/build_fig5_for_r.py)
# Outputs: data/r_stats/fig5/fig5_model_summary.csv

suppressPackageStartupMessages({
  library(lme4); library(lmerTest); library(dplyr)
})

# Variant/artifact-aware paths. config.R's own comment records that a script using a
# relative "tables" path wrote MASKED results over the PUBLISHED raw table on 2026-09-26;
# .dp$TAB_DIR and .dp$R_STATS are the only safe way to address either directory.
# REPO_ROOT idiom copied verbatim from 9_cosinesimilarity_lmm.R.
script_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
if (length(script_arg)) {
  script_path <- normalizePath(sub("^--file=", "", script_arg[1]))
  REPO_ROOT <- dirname(dirname(dirname(script_path)))
} else {
  REPO_ROOT <- normalizePath(file.path(dirname(sys.frame(1)$ofile), "..", ".."))
}
source(file.path(REPO_ROOT, "code", "config.R")); .dp <- disco_paths(REPO_ROOT)
BASE <- file.path(.dp$R_STATS, "fig5")
IN   <- file.path(BASE, "inputs")

zc <- function(x) { s <- sd(x, na.rm = TRUE); if (!is.finite(s) || s == 0) return(x * 0); (x - mean(x, na.rm = TRUE)) / s }

prep <- function(d) {
  d$subject <- as.factor(d$subject)
  if ("experiment" %in% names(d)) {
    d$session <- as.factor(paste(d$subject, d$experiment, sep = ":"))
  } else if ("sess" %in% names(d)) {
    d$session <- as.factor(d$sess)
  } else d$session <- d$subject
  if ("subject_expt_probe" %in% names(d)) d$sep <- as.factor(d$subject_expt_probe)
  if ("region" %in% names(d)) d$region <- as.factor(d$region)
  d
}

# convergence ladder, richest structure first
RE_FULL <- c("(1 | subject)", "(1 | session)", "(1 | sep)", "(1 | region)")

fit_ladder <- function(outcome, pred, data, binomial = FALSE) {
  avail <- RE_FULL[sapply(RE_FULL, function(t) {
    v <- gsub(".*\\| *", "", gsub("\\)", "", t)); v %in% names(data)
  })]
  for (k in length(avail):1) {
    f <- as.formula(paste(outcome, "~", pred, "+", paste(avail[1:k], collapse = " + ")))
    m <- try(suppressWarnings(
      if (binomial)
        glmer(f, data = data, family = binomial(link = "logit"),
              control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5)))
      else
        lmer(f, data = data, REML = TRUE,
             control = lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5)))
    ), silent = TRUE)
    if (!inherits(m, "try-error") && !isSingular(m, tol = 1e-5))
      return(list(model = m, re = paste(avail[1:k], collapse = " + "), dropped = length(avail) - k))
    if (k == 1 && !inherits(m, "try-error"))
      return(list(model = m, re = avail[1], dropped = length(avail) - 1))
  }
  NULL
}

rows <- list()
record <- function(tag, fit, pred, n, nsub, is_binom = FALSE) {
  if (is.null(fit)) { cat(sprintf("%-34s FAILED\n", tag)); return(invisible()) }
  co <- summary(fit$model)$coefficients
  rn <- grep(paste0("^", pred), rownames(co), value = TRUE)[1]
  est <- co[rn, 1]; se <- co[rn, 2]
  p   <- if ("Pr(>|t|)" %in% colnames(co)) co[rn, "Pr(>|t|)"] else co[rn, "Pr(>|z|)"]
  cat(sprintf("%-34s beta=%+.4f  SE=%.4f  p=%.3g   n=%s (%d subj)  RE: %s%s\n",
              tag, est, se, p, format(n, big.mark = ","), nsub, fit$re,
              if (fit$dropped) sprintf("  [dropped %d]", fit$dropped) else ""))
  lo <- est - 1.96 * se; hi <- est + 1.96 * se
  rows[[length(rows) + 1]] <<- data.frame(
    panel = if (is_binom) "B" else "A", model = tag, predictor = pred,
    estimate = est, se = se, ci_low = lo, ci_high = hi,
    OR = if (is_binom) exp(est) else NA_real_,
    OR_low = if (is_binom) exp(lo) else NA_real_,
    OR_high = if (is_binom) exp(hi) else NA_real_,
    stat = est / se, p = p, n = n, n_subjects = nsub,
    random_effects = fit$re, re_terms_dropped = fit$dropped,
    stringsAsFactors = FALSE)
}

cat("\n=== NREM: OFF onset ===\n")
d <- prep(read.csv(file.path(IN, "fig5_cos_off.csv")))
d <- d %>% group_by(subject) %>% mutate(off_z = zc(off_onset_ms)) %>% ungroup() %>% as.data.frame()
dt <- d[is.finite(d$tau_ms), ]
record("M1 tau ~ OFF onset",      fit_ladder("tau_ms",  "off_z", dt), "off_z", nrow(dt), nlevels(droplevels(dt$subject)))
r <- prep(read.csv(file.path(IN, "fig5_reach.csv")))
rn <- r[r$state == "N", ] %>% group_by(subject) %>% mutate(pz = zc(predictor)) %>% ungroup() %>% as.data.frame()
record("M2 reach ~ OFF onset",    fit_ladder("reach_bs", "pz", rn), "pz", nrow(rn), nlevels(droplevels(rn$subject)))

cat("\n=== REM: crowding ===\n")
d2 <- prep(read.csv(file.path(IN, "fig5_cos_crowd.csv")))
d2 <- d2 %>% group_by(subject) %>% mutate(cz = zc(frac50)) %>% ungroup() %>% as.data.frame()
d2t <- d2[is.finite(d2$tau_ms), ]
record("M3 tau ~ crowding",       fit_ladder("tau_ms",  "cz", d2t), "cz", nrow(d2t), nlevels(droplevels(d2t$subject)))
rr <- r[r$state == "R", ] %>% group_by(subject) %>% mutate(pz = zc(predictor)) %>% ungroup() %>% as.data.frame()
record("M4 reach ~ crowding",     fit_ladder("reach_bs", "pz", rr), "pz", nrow(rr), nlevels(droplevels(rr$subject)))

cat("\n=== arousal (binomial) ===\n")
a <- prep(read.csv(file.path(IN, "fig5_arousal.csv")))
an <- a[a$state == "N", ] %>% group_by(subject) %>% mutate(pz = zc(predictor)) %>% ungroup() %>% as.data.frame()
ar <- a[a$state == "R", ] %>% group_by(subject) %>% mutate(pz = zc(predictor)) %>% ungroup() %>% as.data.frame()
record("M5 arousal ~ pre-stim SWA",  fit_ladder("aroused", "pz", an, binomial = TRUE), "pz", nrow(an), nlevels(droplevels(an$subject)), TRUE)
record("M6 arousal ~ pre-stim rate", fit_ladder("aroused", "pz", ar, binomial = TRUE), "pz", nrow(ar), nlevels(droplevels(ar$subject)), TRUE)

if (length(rows)) {
  out <- do.call(rbind, rows)
  out$p_bh <- p.adjust(out$p, method = "BH")      # across the six models, as elsewhere
  dir.create(BASE, showWarnings = FALSE, recursive = TRUE)
  write.csv(out, file.path(BASE, "fig5_model_summary.csv"), row.names = FALSE)
  TAB <- .dp$TAB_DIR
  dir.create(TAB, showWarnings = FALSE, recursive = TRUE)
  write.csv(out, file.path(TAB, "table_s10_fig5_mechanism.csv"), row.names = FALSE)
  cat("\nwrote", file.path(BASE, "fig5_model_summary.csv"), "\n")
  cat("wrote", file.path(TAB, "table_s10_fig5_mechanism.csv"), "\n")
}
