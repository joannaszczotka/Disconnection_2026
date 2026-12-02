#!/usr/bin/env Rscript
# ============================================================================
# Does the preparation AMPLIFY the wake/NREM contrast?  (Reviewer 1, pt 6)
#
# The reviewer's objection is about EFFECT SIZE, not existence: "Recovery sleep after
# enforced wakefulness is enriched in slow wave activity and OFF periods, which is the
# exact phenomenon invoked as the NREM mechanism. Thus, the protocol could amplify the
# NREM/wake contrast in persistence and cortical bistability."
#
# WHY A NEW SCRIPT AND NOT THE EXISTING DAY SPLIT. The reply already shows (a) day-matched
# means for delta power and phasic-REM fraction and (b) every main figure re-rendered per
# day (day1_day2_comparison.ipynb). Neither answers him. Those show the effect is still
# THERE on the non-deprived day; he asked whether it is the same SIZE. The quantity he is
# asking about is the state x day INTERACTION, and before this script nothing in
# code/analysis/ fitted one. This is the same move R1.5 made for arousal: put the
# suspected confound IN the model as a covariate rather than arguing from a null
# difference in a correlate of it.
#
# Day 1 follows 3-5 h of sleep deprivation; day 2 does not.
#
# THE SIGN IS NOT UNIFORM ACROSS THE THREE OUTCOMES, and reading the raw `estimate`
# column as if it were will invert two of the three conclusions. Every contrast below is
# W - N, but wake is HIGHER than NREM for persistence and connectedness and LOWER for
# bistability (NREM is the state with the OFF periods). So a raw interaction of -12 ms on
# tau and +0.21 log-odds on trunc are the SAME finding: the state difference is smaller on
# the deprived day. The CSV therefore carries `orient` (+1 / -1) and `estimate_oriented =
# estimate * orient`, and it is the ORIENTED column that reads the same way throughout:
#     oriented > 0  ->  state difference LARGER after deprivation  ->  his hypothesis
#     oriented < 0  ->  state difference SMALLER after deprivation
# `estimate` is left untouched so the model output is still on the record verbatim.
#
# THE THREE OUTCOMES are the ones his sentence names, each already defined by a published
# model so the day term is the only thing that is new:
#
#   M1  tau_ms   ~ state * day + stimulus + <RE>    persistence of the evoked pattern
#       Within-state cosine half-decay, one row per probe x region x stimulus.
#       Table S9 model 2 (9_cosinesimilarity_lmm.R) with `* day` added.
#
#   M2  peak_cos ~ state * day + stimulus + <RE>    connectedness to the waking ensemble
#       Peak cosine to the WAKE TEMPLATE -- a different producer from M1's within-state
#       curves, and mixing the two is the trap logged in the R3.8 work.
#       Table S9 model 1b with `* day` added.
#
#   M3  trunc    ~ state * day + stimulus + <RE>    cortical bistability
#       P(the evoked response is truncated by a cortical OFF period), binomial.
#
# M3 AND PSEUDOREPLICATION. off_truncation_aligned/per_trial.csv is one row per PROBE per
# trial (3.13 probes/trial), so fitting it as given triples the apparent n and shrinks the
# SEs: probe-level gives OR 1.38 z = 8.8 where the trial-level fit gives OR 1.23 z = 3.3.
# The trial-level collapse below (truncated if ANY cortical probe truncates) is therefore
# the primary fit, and the probe-level one is emitted as a sensitivity spec so the
# inflation is on the record rather than hidden. Same trap as 19_arousal_inclusion_glmm.R's
# M2.
#
# WHY REGION IS A RANDOM EFFECT, and why it matters here specifically. The Fig. R7 OFF
# panels were dropped on 2026-11-13 because `in_off_at_stim` is a per-region occupancy and
# the two days sampled different cortical areas (day 2 oversampled SSp/VISam/VISa, the
# high-OFF areas), so the raw day difference was sampling, not sleep. A region random
# intercept absorbs exactly that, which is what lets the bistability comparison come back.
# At trial level there is no region column left to model, so the collapse is across the
# cortical probes a trial actually has -- stated, not silently dropped.
#
# SPECS. Three fits per outcome, because a single non-significant interaction is weak
# evidence of absence and the reviewer is entitled to ask whether it depends on how we
# fit:
#   primary        as above
#   no_stimulus    the literal table S9 structure, which carries no stimulus term. Kept
#                  because `primary` departs from it; the day comparison is vulnerable to
#                  the two days having different stimulus mixes, which is why `primary`
#                  controls for it.
#   restricted     only the animals recorded on BOTH days, so the contrast is within-animal
#                  and cannot be carried by which animals happened to return for day 2.
#   probe_level    M3 only -- the pseudoreplicated fit, for comparison.
#
# ONE BH FAMILY over the three PRIMARY interaction terms. M1-M3 answer one reviewer point,
# so they are corrected together; 12_fig5_mechanism_lmm.R and 19_arousal_inclusion_glmm.R
# set that precedent. The sensitivity specs are NOT in the family -- they are the same
# hypothesis refitted, not new ones, and correcting over them would dilute the three the
# point rests on. Neither are the stimulus contrasts, which are nuisance controls.
#
# A CAVEAT THAT BELONGS IN ANY SENTENCE BUILT ON THIS: day 2 is not a rested control. It
# follows day 1's deprivation AND a 3-5 h recording. That makes the comparison
# conservative, not clean, and a null here is "no evidence of amplification", not
# "the days are equivalent".
#
# Reads:  data/r_stats/<artifact>/cosine/cosine_summary.csv
#         data/r_stats/<artifact>/off_lmm/inputs/off_truncation_aligned/per_trial.csv
#           (both already staged for table S9 and the fig-5 chain; this script adds no
#            new preprocessing step)
# Writes: data/r_stats/<artifact>/day_state_interaction.csv
#
# RUN
#   DISCO_ARTIFACT=masked DISCO_COHORT=standard \
#     Rscript code/analysis/20_day_state_interaction.R
# ============================================================================
suppressPackageStartupMessages({
  library(lme4)
  library(lmerTest)
  library(emmeans)
  library(dplyr)
})

args <- commandArgs(trailingOnly = FALSE)
script_arg <- grep("^--file=", args, value = TRUE)
REPO_ROOT <- if (length(script_arg)) {
  normalizePath(file.path(dirname(normalizePath(sub("^--file=", "", script_arg[1]))), "..", ".."))
} else normalizePath(".")
source(file.path(REPO_ROOT, "code", "config.R"))
.dp <- disco_paths(REPO_ROOT)
.dc <- disco_cohort(REPO_ROOT)

COS_CSV <- file.path(.dp$R_STATS, "cosine", "cosine_summary.csv")
OFF_CSV <- file.path(.dp$R_STATS, "off_lmm", "inputs",
                     "off_truncation_aligned", "per_trial.csv")
for (p in c(COS_CSV, OFF_CSV)) if (!file.exists(p)) stop("missing input: ", p)
cat(sprintf("artifact=%s cohort=%s\n  r_stats=%s\n",
            Sys.getenv("DISCO_ARTIFACT", "raw"), .dc$COHORT, .dp$R_STATS))

STIMS  <- c("flash", "click", "puff")
CORTEX <- c("VISp", "VISpm", "VISa", "VISam", "SSp", "SSs",
            "MOp", "MOs", "AUD", "ACA", "RSP")
DAYMAP <- c("discoflow-day1" = "d1", "discoflow-day2" = "d2")
STATES <- c("W", "N")                       # the contrast the reviewer is asking about

prep <- function(d) {
  d <- d[.dc$in_cohort(d$subject_expt_probe), ]
  d$day <- unname(DAYMAP[d$experiment])
  d <- d[!is.na(d$day) & d$stimulus %in% STIMS & d$state %in% STATES, ]
  d$session <- paste(d$subject, d$experiment, sep = ":")
  d$sep     <- d$subject_expt_probe
  d
}

# ---- outcome tables --------------------------------------------------------
cos_raw <- prep(read.csv(COS_CSV, stringsAsFactors = FALSE))
stage_cos <- function(outcome) {
  atype <- c(tau_ms = "within_state", peak_cos = "wake_template")[[outcome]]
  d <- cos_raw[cos_raw$analysis_type == atype, ]
  d$y <- d[[outcome]]
  d[is.finite(d$y), c("subject", "session", "sep", "region", "stimulus",
                      "state", "day", "y")]
}

off_raw <- prep(read.csv(OFF_CSV, stringsAsFactors = FALSE))
off_raw <- off_raw[off_raw$region %in% CORTEX, ]
off_raw$y <- as.integer(toupper(as.character(off_raw$has_truncating_off)) %in% c("TRUE", "1"))
stage_off <- function(unit = "trial") {
  if (unit == "probe")
    return(off_raw[, c("subject", "session", "sep", "region", "stimulus",
                       "state", "day", "y")])
  off_raw %>%
    group_by(subject, session, stimulus, state, day, trial_time) %>%
    summarise(y = max(y), n_probe = n_distinct(probe), .groups = "drop") %>%
    as.data.frame()
}

# ---- fitting ---------------------------------------------------------------
RE_COS   <- c("(1 | subject)", "(1 | session)", "(1 | sep)", "(1 | region)", "(1 | sep:region)")
RE_TRIAL <- c("(1 | subject)", "(1 | session)")
RE_PROBE <- c("(1 | subject)", "(1 | session)", "(1 | sep)", "(1 | region)")
ctrl <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 5e4))

fit_ladder <- function(d, fam, fixed, re, label) {
  one <- function(r) {
    f <- as.formula(paste(fixed, "+", paste(r, collapse = " + ")))
    if (fam == "gaussian") lmer(f, data = d)
    else glmer(f, data = d, family = binomial(link = "logit"), control = ctrl)
  }
  m <- one(re)
  # 9_cosinesimilarity_lmm.R's ladder, verbatim: sep:region -> sep -> session
  for (dd in c("(1 | sep:region)", "(1 | sep)", "(1 | session)")) {
    if (!isSingular(m)) break
    if (!(dd %in% re)) next
    re <- setdiff(re, dd)
    cat(sprintf("  [%s] singular -> dropped %s\n", label, dd))
    m <- one(re)
  }
  list(fit = m, re = paste(re, collapse = " + "))
}

tidy_fit <- function(f, outcome, spec, d) {
  m <- f$fit
  s <- as.data.frame(summary(m)$coefficients)
  pcol <- grep("^Pr", names(s), value = TRUE)[1]
  fixed <- data.frame(block = "fixed", term = rownames(s),
                      estimate = s[[1]], se = s[[2]], p = s[[pcol]],
                      stringsAsFactors = FALSE)
  em <- emmeans(m, ~ state * day)
  simple <- as.data.frame(pairs(emmeans(m, ~ state | day), adjust = "none"))
  simple <- data.frame(block = "simple",
                       term = paste0(simple$contrast, " | ", simple$day),
                       estimate = simple$estimate, se = simple$SE,
                       p = simple$p.value, stringsAsFactors = FALSE)
  # The DAY effect WITHIN each state -- a different question from the interaction, and
  # the one JS asked on 2026-11-27: "are responses truncated more on day 2? shouldn't."
  # The reviewer's hypothesis needs the deprived day to be the more bistable / more
  # persistent one, so d1 - d2 is its own prediction and is reported separately rather
  # than inferred from the day main effect (which is the day-1-reference state only).
  # NO ORIENTATION IS APPLIED to this block: `orient` flips a W - N contrast so that
  # positive means "bigger state difference", which is not what a day contrast measures.
  # Read `estimate` here, and read it as d1 - d2 in the outcome's own units.
  sday <- as.data.frame(pairs(emmeans(m, ~ day | state), adjust = "none"))
  sday <- data.frame(block = "simple_day",
                     term = paste0(sday$contrast, " | ", sday$state),
                     estimate = sday$estimate, se = sday$SE,
                     p = sday$p.value, stringsAsFactors = FALSE)
  ic <- as.data.frame(contrast(em, interaction = c("pairwise", "pairwise")))
  inter <- data.frame(block = "interaction",
                      term = "(W-N | d1) - (W-N | d2)",
                      estimate = ic$estimate, se = ic$SE, p = ic$p.value,
                      stringsAsFactors = FALSE)
  out <- rbind(fixed, simple, sday, inter)
  out$ci_low  <- out$estimate - 1.959964 * out$se
  out$ci_high <- out$estimate + 1.959964 * out$se
  out$outcome <- outcome
  out$spec    <- spec
  out$re_struct <- f$re
  out$n          <- nrow(d)
  out$n_subjects <- length(unique(d$subject))
  out
}

run <- function(outcome, spec) {
  if (outcome == "trunc") {
    unit <- if (spec == "probe_level") "probe" else "trial"
    d <- stage_off(unit); fam <- "binomial"
    re <- if (unit == "probe") RE_PROBE else RE_TRIAL
  } else {
    d <- stage_cos(outcome); fam <- "gaussian"; re <- RE_COS
  }
  if (spec == "restricted") {
    both <- intersect(unique(d$subject[d$day == "d1"]), unique(d$subject[d$day == "d2"]))
    d <- d[d$subject %in% both, ]
  }
  d$state <- factor(d$state, levels = STATES)
  d$day   <- factor(d$day,   levels = c("d1", "d2"))
  for (v in c("subject", "session", "sep", "region", "stimulus"))
    if (v %in% names(d)) d[[v]] <- factor(d[[v]])
  re <- re[vapply(re, function(t)
    all(all.vars(as.formula(paste("~", sub("^\\(1 \\| ", "", sub("\\)$", "", t))))) %in% names(d)),
    logical(1))]
  fixed <- if (spec == "no_stimulus") "y ~ state * day" else "y ~ state * day + stimulus"
  lab <- paste(outcome, spec, sep = "/")
  cat(sprintf("\n%s  n=%s  animals=%d  [%s]  %s\n", lab, format(nrow(d), big.mark = ","),
              length(unique(d$subject)), fam, fixed))
  tidy_fit(fit_ladder(d, fam, fixed, re, lab), outcome, spec, d)
}

SPECS <- list(tau_ms   = c("primary", "no_stimulus", "restricted"),
              peak_cos = c("primary", "no_stimulus", "restricted"),
              trunc    = c("primary", "no_stimulus", "restricted", "probe_level"))

res <- do.call(rbind, unlist(lapply(names(SPECS), function(oc)
  lapply(SPECS[[oc]], function(sp) run(oc, sp))), recursive = FALSE))

# ---- one BH family over the three PRIMARY interactions ---------------------
# +1 where wake exceeds NREM, -1 where NREM exceeds wake; see the sign note in the header.
ORIENT <- c(tau_ms = 1, peak_cos = 1, trunc = -1)
res$orient <- unname(ORIENT[res$outcome])
# A day contrast is not a state contrast, so the "bigger wake/NREM difference" sign rule
# does not apply to it; orienting it would print a number nobody can read. NA, deliberately.
res$orient[res$block == "simple_day"] <- NA_real_
res$estimate_oriented <- res$estimate * res$orient
res$ci_low_oriented  <- pmin(res$ci_low, res$ci_high) * res$orient
res$ci_high_oriented <- pmax(res$ci_low, res$ci_high) * res$orient
.swap <- !is.na(res$orient) & res$orient < 0   # simple_day rows are NA on purpose
res[.swap, c("ci_low_oriented", "ci_high_oriented")] <-
  res[.swap, c("ci_high_oriented", "ci_low_oriented")]

res$in_family <- res$block == "interaction" & res$spec == "primary"
res$p_bh <- NA_real_
res$p_bh[res$in_family] <- p.adjust(res$p[res$in_family], method = "BH")
res$artifact <- Sys.getenv("DISCO_ARTIFACT", "raw")
res$cohort   <- .dc$COHORT
res$variant  <- Sys.getenv("DISCO_VARIANT", "main")

out <- file.path(.dp$R_STATS, "day_state_interaction.csv")
write.csv(res[, c("outcome", "spec", "block", "term", "estimate", "se",
                  "ci_low", "ci_high", "orient", "estimate_oriented",
                  "ci_low_oriented", "ci_high_oriented",
                  "p", "p_bh", "in_family", "re_struct",
                  "n", "n_subjects", "artifact", "cohort", "variant")],
          out, row.names = FALSE)
cat(sprintf("\nsaved: %s  (%d rows)\n\n", out, nrow(res)))

cat("INTERACTION, ORIENTED so that every outcome reads the same way:\n")
cat("  negative = the wake/NREM difference is SMALLER on the sleep-deprived day\n")
cat("  positive = larger after deprivation, i.e. the reviewer's hypothesis\n\n")
print(res[res$block == "interaction",
          c("outcome", "spec", "estimate_oriented", "ci_low_oriented",
            "ci_high_oriented", "p", "p_bh")],
      row.names = FALSE, digits = 3)
cat("\nDAY difference WITHIN each state (primary spec) -- raw units, d1 - d2.\n")
cat("  his hypothesis needs day 1 to be the more persistent / more bistable day:\n")
cat("  tau_ms > 0, peak_cos > 0, trunc > 0.  NOT oriented; read `estimate`.\n\n")
print(res[res$block == "simple_day" & res$spec == "primary",
          c("outcome", "term", "estimate", "ci_low", "ci_high", "p")],
      row.names = FALSE, digits = 3)

cat("\nstate difference within each day (primary spec), oriented the same way\n\n")
print(res[res$block == "simple" & res$spec == "primary",
          c("outcome", "term", "estimate_oriented",
            "ci_low_oriented", "ci_high_oriented")],
      row.names = FALSE, digits = 3)
