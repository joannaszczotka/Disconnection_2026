# 12_fig5_mechanism_lmm.R
#
# Fig 5: the six single-trial claims of the "intrinsic bistability / intrinsic crowding"
# paragraph, as mixed models rather than per-animal rank tests.
#
#   NREM, OFF timing   M1  tau_ms       ~ off_onset_ms  how long the pattern lasts
#                      M2  d_active_pct ~ off_onset_ms  how much of the population joins
#   REM, crowding      M3  tau_ms       ~ frac50
#                      M4  d_active_pct ~ frac50
#   arousal            M5  aroused      ~ swa_log     (N)   binomial
#                      M6  aroused      ~ pre_rate_hz (R)   binomial
#   tier interaction   M7  tau_ms ~ off_z   * tier  (N)   panels B vs C
#                      M8  tau_ms ~ crowd_z * tier  (R)   panels G vs H
#
# TIER ARM, 2026-11-02 -- Fig. 5 gained brainstem counterparts to the two cosine panels
# (B cortex / C brainstem in NREM, G cortex / H brainstem in REM). Their claim is that
# the effect is LOCAL TO CORTEX, and "cortex significant, brainstem not" is an argument
# from absence that a reader answers with "brainstem is underpowered". M7/M8 test the
# claim directly, as an interaction, with the per-tier simple slopes reported beside it.
# They are their OWN BH family, so M1-M6 p_bh do not move.
#
# OUTCOME CHANGE, 2026-11-02 -- M2 and M4 USED to fit `reach_bs`, the fraction of
# RECRUITED REGIONS per trial (ns was 3 to 7), i.e. a 0-7 region count modelled as a
# population measure. Fig. 5 panels C and H no longer plot it. The outcome is now
# `d_active_pct` = delta neurons active (%): per trial, the % of that trial's cortical
# units crossing 1 SD above their own baseline at any point in 0-190 ms, MINUS the same
# count over the 190 ms before the stimulus, so each trial carries its own chance level.
# Staged by code/preprocessing/stage_neurons_active_per_trial.py from active_timecourse.
# M2/M4 estimates are in percentage points of UNITS and are NOT comparable to the old
# reach numbers -- different outcome, different units, different n. M1/M3/M5/M6 are
# untouched, as is the random structure and the convergence ladder.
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
# Inputs : <r_stats>/fig5/inputs/*.csv   (code/preprocessing/build_fig5_for_r.py)
# Outputs: <r_stats>/fig5/fig5_model_summary.csv
#          <tab_dir>/table_s11_fig5_mechanism.csv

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

# One builder for every row, so the interaction and simple-slope rows cannot drift out of
# column alignment with the six primary models.
#   fig_panels  which panel(s) of Fig. 5 the row backs -- a LABEL, nothing is computed
#               from it. The statistics live here, not as asterisks on the figure.
#   bh_family   which family the BH correction is taken over. Empty = not in any family
#               (the simple slopes, which are a decomposition of an interaction already
#               corrected, not six more independent tests).
push <- function(tag, pred, est, se, stat, p, n, nsub, re, dropped,
                 tab = "A", is_binom = FALSE, fig = "", fam = "fig5_primary") {
  lo <- est - 1.96 * se; hi <- est + 1.96 * se
  rows[[length(rows) + 1]] <<- data.frame(
    panel = tab, model = tag, predictor = pred,
    estimate = est, se = se, ci_low = lo, ci_high = hi,
    OR = if (is_binom) exp(est) else NA_real_,
    OR_low = if (is_binom) exp(lo) else NA_real_,
    OR_high = if (is_binom) exp(hi) else NA_real_,
    stat = stat, p = p, n = n, n_subjects = nsub,
    random_effects = re, re_terms_dropped = dropped,
    fig_panels = fig, bh_family = fam,
    stringsAsFactors = FALSE)
}

# `coef` names the coefficient explicitly. The default keeps the old prefix match, which
# is right for a single-term model but WRONG for an interaction: "^pz" matches the main
# effect `pz` before `pz:tierbrainstem`, so the interaction models pass coef = ... .
record <- function(tag, fit, pred, n, nsub, is_binom = FALSE,
                   coef = NULL, tab = NULL, fig = "", fam = "fig5_primary") {
  if (is.null(fit)) { cat(sprintf("%-34s FAILED\n", tag)); return(invisible()) }
  co <- summary(fit$model)$coefficients
  rn <- if (is.null(coef)) grep(paste0("^", pred), rownames(co), value = TRUE)[1] else coef
  if (is.na(rn) || !(rn %in% rownames(co))) {
    cat(sprintf("%-34s NO SUCH COEFFICIENT (%s); have: %s\n",
                tag, if (is.null(coef)) pred else coef,
                paste(rownames(co), collapse = ", ")))
    return(invisible())
  }
  est <- co[rn, 1]; se <- co[rn, 2]
  p   <- if ("Pr(>|t|)" %in% colnames(co)) co[rn, "Pr(>|t|)"] else co[rn, "Pr(>|z|)"]
  cat(sprintf("%-34s beta=%+.4f  SE=%.4f  p=%.3g   n=%s (%d subj)  RE: %s%s\n",
              tag, est, se, p, format(n, big.mark = ","), nsub, fit$re,
              if (fit$dropped) sprintf("  [dropped %d]", fit$dropped) else ""))
  push(tag, pred, est, se, est / se, p, n, nsub, fit$re, fit$dropped,
       tab = if (is.null(tab)) (if (is_binom) "B" else "A") else tab,
       is_binom = is_binom, fig = fig, fam = fam)
}

cat("\n=== NREM: OFF onset ===\n")
d <- prep(read.csv(file.path(IN, "fig5_cos_off.csv")))
d <- d %>% group_by(subject) %>% mutate(off_z = zc(off_onset_ms)) %>% ungroup() %>% as.data.frame()
dt <- d[is.finite(d$tau_ms), ]
record("M1 tau ~ OFF onset",      fit_ladder("tau_ms",  "off_z", dt), "off_z", nrow(dt), nlevels(droplevels(dt$subject)), fig = "B")
# fig5_reach.csv is GONE: reach_per_trial.parquet is a dead input with no producer.
r <- prep(read.csv(file.path(IN, "fig5_neurons_active.csv")))
rn <- r[r$state == "N", ] %>% group_by(subject) %>% mutate(pz = zc(predictor)) %>% ungroup() %>% as.data.frame()
record("M2 neurons active ~ OFF onset", fit_ladder("d_active_pct", "pz", rn), "pz", nrow(rn), nlevels(droplevels(rn$subject)), fig = "D")

cat("\n=== REM: crowding ===\n")
d2 <- prep(read.csv(file.path(IN, "fig5_cos_crowd.csv")))
d2 <- d2 %>% group_by(subject) %>% mutate(cz = zc(frac50)) %>% ungroup() %>% as.data.frame()
d2t <- d2[is.finite(d2$tau_ms), ]
record("M3 tau ~ crowding",       fit_ladder("tau_ms",  "cz", d2t), "cz", nrow(d2t), nlevels(droplevels(d2t$subject)), fig = "G")
rr <- r[r$state == "R", ] %>% group_by(subject) %>% mutate(pz = zc(predictor)) %>% ungroup() %>% as.data.frame()
record("M4 neurons active ~ crowding", fit_ladder("d_active_pct", "pz", rr), "pz", nrow(rr), nlevels(droplevels(rr$subject)), fig = "I")

cat("\n=== arousal (binomial) ===\n")
a <- prep(read.csv(file.path(IN, "fig5_arousal.csv")))
an <- a[a$state == "N", ] %>% group_by(subject) %>% mutate(pz = zc(predictor)) %>% ungroup() %>% as.data.frame()
ar <- a[a$state == "R", ] %>% group_by(subject) %>% mutate(pz = zc(predictor)) %>% ungroup() %>% as.data.frame()
record("M5 arousal ~ pre-stim SWA",  fit_ladder("aroused", "pz", an, binomial = TRUE), "pz", nrow(an), nlevels(droplevels(an$subject)), TRUE)
record("M6 arousal ~ pre-stim rate", fit_ladder("aroused", "pz", ar, binomial = TRUE), "pz", nrow(ar), nlevels(droplevels(ar$subject)), TRUE)

cat("\n=== TIER INTERACTION: is the effect local to cortex? ===\n")
# Fig. 5 now shows the wake-template cosine for CORTEX and BRAINSTEM side by side --
# B/C by OFF onset in NREM, G/H by crowding in REM -- and the claim those four panels
# make is that the effect is LOCAL TO CORTEX: cortical OFF periods degrade the cortical
# trajectory while the brainstem one is left intact, so this is not a global change of
# state. A significant cortex model beside a non-significant brainstem model does NOT
# establish that. It is an argument from absence, and the obvious objection -- "brainstem
# is simply underpowered" -- goes unanswered. The test of the claim is the INTERACTION:
# does the slope on OFF onset (or crowding) DIFFER between tiers?
#
# Reported with it: the simple slope within each tier, from emmeans. The interaction
# alone says "they differ"; a reader also needs "and here is each one", and the per-tier
# slope is what panels C and H are actually showing.
#
# M7/M8 are a SEPARATE BH family from M1-M6. Dropping them into the six-model family
# would silently move the published p_bh of M1-M6, and the simple slopes are a
# decomposition of a correction already applied, not two more independent tests -- they
# carry raw p and no family. See the BH block at the foot of this script.
#
# Z-SCORING. The predictor is z-scored within SUBJECT over the pooled frame, not within
# subject x tier. off_onset_ms and frac50 are trial-level CORTICAL quantities that mean
# the same thing in both arms, so one scale per subject is what makes the interaction a
# difference of slopes per the SAME 1 SD; a per-tier scale would put a units difference
# inside the interaction term. The cortex rows therefore carry a slightly different z
# from M1/M3 (the row set they are standardised over differs), so the cortex simple slope
# sits close to, but is not identical with, M1/M3.
suppressPackageStartupMessages(library(emmeans))
# emmeans falls back to asymptotic df above lmerTest.limit = 3000 WITHOUT failing, which
# would quietly give these simple slopes z-tests while every other df in the table is
# Satterthwaite. Raised past our n so the fallback cannot happen silently.
emm_options(lmerTest.limit = 2e5, pbkrtest.limit = 0)

tier_model <- function(file, raw_pred, tag_ix, tag_fmt, fig_ix, fig_cx, fig_bs) {
  d <- prep(read.csv(file.path(IN, file)))
  d$tier <- factor(d$tier, levels = c("cortex", "brainstem"))   # cortex = reference
  d <- d %>% group_by(subject) %>% mutate(pz = zc(.data[[raw_pred]])) %>%
       ungroup() %>% as.data.frame()
  # tau_ms is undefined where the trajectory never falls below half of its peak, and that
  # rate DIFFERS BY TIER -- printed here because it is the one real caveat on M7/M8:
  # the fit is complete-case over a subset whose selection is not the same in both arms.
  cc <- tapply(is.finite(d$tau_ms), d$tier, mean)
  cat(sprintf("  tau defined on %.1f%% of cortex and %.1f%% of brainstem region-trials\n",
              100 * cc[["cortex"]], 100 * cc[["brainstem"]]))
  d <- d[is.finite(d$tau_ms) & is.finite(d$pz), ]
  nt <- table(d$tier)
  nsub_t <- function(tr) nlevels(droplevels(d$subject[d$tier == tr]))
  # both arms, and the subjects contributing BOTH -- a tier contrast carried entirely by
  # animals that appear in only one arm would be a between-animal comparison in disguise
  both <- length(intersect(unique(as.character(d$subject[d$tier == "cortex"])),
                           unique(as.character(d$subject[d$tier == "brainstem"]))))
  cat(sprintf("  %s: %s cortex / %s brainstem region-trials  (%d / %d subjects, %d in both)\n",
              raw_pred, format(nt[["cortex"]], big.mark = ","),
              format(nt[["brainstem"]], big.mark = ","),
              nsub_t("cortex"), nsub_t("brainstem"), both))
  fit <- fit_ladder("tau_ms", "pz * tier", d)
  if (is.null(fit)) { cat(sprintf("%-34s FAILED\n", tag_ix)); return(invisible()) }
  record(tag_ix, fit, "pz:tier", nrow(d), nlevels(droplevels(d$subject)),
         coef = "pz:tierbrainstem", tab = "C", fig = fig_ix, fam = "fig5_tier_interaction")

  # simple slopes, same model, so they are guaranteed consistent with the interaction
  et <- as.data.frame(summary(emtrends(fit$model, ~ tier, var = "pz",
                                       lmer.df = "satterthwaite"),
                              infer = c(TRUE, TRUE)))
  tcol <- grep("\\.trend$", names(et), value = TRUE)[1]
  for (i in seq_len(nrow(et))) {
    tr <- as.character(et$tier[i]); nn <- sum(d$tier == tr)
    cat(sprintf("%-34s beta=%+.4f  SE=%.4f  p=%.3g   n=%s (%d subj)\n",
                sprintf(tag_fmt, tr), et[[tcol]][i], et$SE[i], et$p.value[i],
                format(nn, big.mark = ","), nsub_t(tr)))
    push(sprintf(tag_fmt, tr), "pz", et[[tcol]][i], et$SE[i],
         et[[tcol]][i] / et$SE[i], et$p.value[i], nn, nsub_t(tr),
         fit$re, fit$dropped, tab = "C",
         fig = if (tr == "cortex") fig_cx else fig_bs, fam = "")
  }
}

tier_model("fig5_cos_off_tier.csv",   "off_onset_ms",
           "M7 tau ~ OFF onset x tier", "M7 tau ~ OFF onset, %s",
           "B vs C", "B", "C")
tier_model("fig5_cos_crowd_tier.csv", "frac50",
           "M8 tau ~ crowding x tier",  "M8 tau ~ crowding, %s",
           "G vs H", "G", "H")


if (length(rows)) {
  out <- do.call(rbind, rows)
  # BH WITHIN family, not across the whole file. "fig5_primary" is the original six
  # models and is adjusted over exactly those six, so their p_bh is unchanged by the
  # arrival of the tier models. "fig5_tier_interaction" is M7+M8. Rows with no family
  # (the simple slopes) keep a raw p and get no p_bh, because they decompose an
  # interaction that has already been corrected.
  out$p_bh <- NA_real_
  for (f in setdiff(unique(out$bh_family), "")) {
    i <- which(out$bh_family == f)
    out$p_bh[i] <- p.adjust(out$p[i], method = "BH")
  }
  dir.create(BASE, showWarnings = FALSE, recursive = TRUE)
  write.csv(out, file.path(BASE, "fig5_model_summary.csv"), row.names = FALSE)
  TAB <- .dp$TAB_DIR
  dir.create(TAB, showWarnings = FALSE, recursive = TRUE)
  write.csv(out, file.path(TAB, "table_s11_fig5_mechanism.csv"), row.names = FALSE)
  cat("\nwrote", file.path(BASE, "fig5_model_summary.csv"), "\n")
  cat("wrote", file.path(TAB, "table_s11_fig5_mechanism.csv"), "\n")
}
