# 18_adaptation_lmm.R
# Fig S2 (R2.3): does the evoked response adapt across a session, and does that depend
# on how densely the stimulus is repeated?
#
#   y ~ pos_c * regime + (1 | animal/session) + (1 | neuron_uid)
#
# fitted separately per vigilance state and per anatomical unit, because the whole claim
# is that adaptation is specific to forebrain AND to waking, and a pooled fit would
# average that away.
#
# WHY THIS EXISTS. Fig S2 answers the reviewer's question "are the responses you report
# adapted away by repetition?", and its panels carried only bootstrap CIs over NEURONS,
# pooled across sessions and animals. That is not how the rest of the paper infers
# anything -- (1|subject) appears in 46 fits, (1|neuron_uid) in 41, and ten of the
# analysis scripts BH-correct their families of tests. It also changed an answer: on the
# submitted schedule the waking forebrain response reads +0.27 Hz [+0.14, +0.41] with
# neurons as the unit, a SIGNIFICANT INCREASE, and -0.01 Hz [-0.40, +0.41] with sessions.
# Session means span +4.70 to -3.54 Hz, so between-session variance dominates entirely.
#
# THE TERMS, and what each one answers:
#   pos_c               the slope under the IRREGULAR schedule, which is the reference
#                       level. This is the paper's claim: it should be ~0. `pos` runs 0->1
#                       across the session and is centred, so the coefficient is the
#                       change in Hz from the first to the last click of that state --
#                       the same quantity the figure's "first -> last" annotation shows.
#   pos_c:regimefast    the EXTRA decline on the 2.09 s train. This is the control: the
#                       measurement has to be able to see adaptation where it exists.
#   regimefast          a level difference at mid-session. Reported, not interpreted: the
#                       two regimes are different animals, so this is a cohort contrast
#                       and not an experimental effect.
#
# THE FAST ARM IS TWO ANIMALS PER CELL -- forebrain is Waxey + Dua, brainstem is Batman +
# Dua (Batman has no forebrain, Waxey no brainstem). A random intercept cannot be
# estimated from two levels, so the ladder below will usually drop to (1|session) or
# (1|neuron_uid) in any fit that includes the train. `re_struct` records which rung
# survived and `n_animals_fast` carries the 2 explicitly, so a reader can see that the
# interaction term rests on two animals however small its p-value is.
#
# Random effects ladder, richest non-singular kept:
#   1. (1 | animal/session) + (1 | neuron_uid)
#   2. (1 | session) + (1 | neuron_uid)
#   3. (1 | neuron_uid)
#
# Reads:  data/r_stats/<artifact>/adaptation/inputs/per_neuron_bin.csv
#           (code/preprocessing/stage_adaptation_for_r.py)
# Writes: data/r_stats/<artifact>/adaptation/adaptation_contrasts.csv
#
# Run:   DISCO_ARTIFACT=masked DISCO_COHORT=standard Rscript code/analysis/18_adaptation_lmm.R
# Needs: lme4, lmerTest

suppressPackageStartupMessages({ library(lme4); library(lmerTest) })

get_script_dir <- function() {
  a <- commandArgs(trailingOnly = FALSE); m <- grep("^--file=", a, value = TRUE)
  if (length(m)) dirname(normalizePath(sub("^--file=", "", m[1]))) else getwd()
}
REPO_ROOT <- normalizePath(file.path(get_script_dir(), "..", ".."))
source(file.path(REPO_ROOT, "code", "config.R"))
.dp <- disco_paths(REPO_ROOT); .dc <- disco_cohort(REPO_ROOT)

IN  <- file.path(.dp$R_STATS, "adaptation", "inputs", "per_neuron_bin.csv")
OUT <- file.path(.dp$R_STATS, "adaptation", "adaptation_contrasts.csv")
dir.create(dirname(OUT), recursive = TRUE, showWarnings = FALSE)
if (!file.exists(IN))
  stop(sprintf("Not found: %s\n  Run stage_adaptation_for_r.py first.", IN))

d <- read.csv(IN, stringsAsFactors = FALSE)
# NO cohort filter here. The staging script already applied it, and it is ASYMMETRIC --
# the fast arm is pinned to the three FAST_ISI animals because DISCO_COHORT=standard is
# defined as extended minus exactly those three. Re-filtering here would delete the arm.
cat(sprintf("[cohort] %s  adaptation: %d rows (filter applied at staging)\n",
            .dc$COHORT, nrow(d)))

d$regime <- factor(d$regime, levels = c("irregular", "fast"))
d$pos_c  <- d$pos - 0.5                       # Hz per full session, centred at mid-session
for (v in c("animal", "session", "neuron_uid", "state", "grp", "div")) d[[v]] <- factor(d[[v]])

ctrl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
# THE SLOPE MUST BE ALLOWED TO VARY BY SESSION. Adaptation IS a slope, so a ladder of
# random INTERCEPTS only -- which is what this script fitted first -- forces every session
# to share one slope and lets the fixed effect be carried by whichever sessions contribute
# the most neurons. That is not hypothetical: with intercepts only, waking cortex came out
# at +0.58 Hz per session, q = 1.2e-08, while the per-session slopes were +0.02 Hz at the
# median with 23 of 46 sessions going up (Wilcoxon p = 0.38). The "effect" was Arvid's 601
# neurons at +2.43 and Ernie's 283 at +1.84 outvoting the median session at zero.
#
# `(pos_c | session)` gives each session its own slope, so the fixed effect is the average
# of session slopes rather than of neurons, which is the quantity the claim is about.
LADDER <- c("(pos_c|animal/session)+(1|neuron_uid)" = "(pos_c | animal/session) + (1 | neuron_uid)",
            "(pos_c|session)+(1|neuron_uid)"        = "(pos_c | session) + (1 | neuron_uid)",
            "(pos_c|session)"                       = "(pos_c | session)",
            "(1|animal/session)+(1|neuron_uid)"     = "(1 | animal/session) + (1 | neuron_uid)",
            "(1|session)+(1|neuron_uid)"            = "(1 | session) + (1 | neuron_uid)",
            "(1|neuron_uid)"                        = "(1 | neuron_uid)")

fit_cell <- function(dd) {
  dd <- droplevels(dd[is.finite(dd$y) & is.finite(dd$pos_c), ])
  if (nrow(dd) < 100 || nlevels(dd$regime) < 2) return(NULL)
  for (nm in names(LADDER)) {
    form <- as.formula(paste("y ~ pos_c * regime +", LADDER[[nm]]))
    m <- suppressWarnings(tryCatch(lmer(form, dd, control = ctrl), error = function(e) NULL))
    if (!is.null(m) && !lme4::isSingular(m, tol = 1e-4))
      return(list(m = m, re = nm, d = dd))
  }
  # Every rung singular is a RESULT, not a failure: with two animals in the train arm the
  # animal variance is not identifiable. Keep the simplest rung and say so.
  form <- as.formula(paste("y ~ pos_c * regime +", LADDER[[length(LADDER)]]))
  m <- suppressWarnings(tryCatch(lmer(form, dd, control = ctrl), error = function(e) NULL))
  if (is.null(m)) return(NULL)
  list(m = m, re = paste0(names(LADDER)[length(LADDER)], " (all singular)"), d = dd)
}

res <- list()
collect <- function(f, scope, unit, st) {
  co <- summary(f$m)$coefficients
  dd <- f$d
  nf <- nlevels(droplevels(dd$animal[dd$regime == "fast"]))
  ni <- nlevels(droplevels(dd$animal[dd$regime == "irregular"]))
  for (term in rownames(co)) {
    if (term == "(Intercept)") next
    res[[length(res) + 1]] <<- data.frame(
      scope = scope, unit = unit, state = st, term = term,
      n = nrow(dd), n_neurons = nlevels(droplevels(dd$neuron_uid)),
      n_sessions = nlevels(droplevels(dd$session)),
      n_animals_fast = nf, n_animals_irregular = ni,
      re_struct = f$re, estimate = co[term, "Estimate"], se = co[term, "Std. Error"],
      df = co[term, "df"], stat = co[term, "t value"], p = co[term, "Pr(>|t|)"])
  }
  cat(sprintf("\n--- %s / %s / %s  [%s, n=%d bins, %d neurons, fast animals=%d] ---\n",
              scope, unit, st, f$re, nrow(dd), nlevels(droplevels(dd$neuron_uid)), nf))
  for (term in rownames(co)) if (term != "(Intercept)")
    cat(sprintf("   %-18s beta=%+.4f  SE=%.4f  t=%+7.2f  p=%.3g\n",
                term, co[term, 1], co[term, 2], co[term, 4], co[term, 5]))
}

# ── part 1 · the claim: forebrain vs brainstem, per state ───────────────────
for (st in levels(d$state)) for (dv in c("forebrain", "brainstem")) {
  f <- fit_cell(d[d$state == st & d$div == dv, ])
  if (is.null(f)) { cat(sprintf("  skipped %s/%s\n", dv, st)); next }
  collect(f, "division", dv, st)
}

# ── part 2 · resolved to the five families, for the table ───────────────────
for (st in levels(d$state)) for (g in levels(d$grp)) {
  f <- fit_cell(d[d$state == st & d$grp == g, ])
  if (is.null(f)) { cat(sprintf("  skipped %s/%s\n", g, st)); next }
  collect(f, "family", g, st)
}

res <- do.call(rbind, res)
# BH-FDR within each (scope, term, state) family of units -- i.e. across the units
# compared side by side in one panel of the table, which is the comparison a reader makes.
res$q_fdr <- NA_real_
for (sc in unique(res$scope)) for (tm in unique(res$term)) for (st in unique(res$state)) {
  mk <- res$scope == sc & res$term == tm & res$state == st
  if (any(mk)) res$q_fdr[mk] <- p.adjust(res$p[mk], method = "BH")
}
write.csv(res, OUT, row.names = FALSE)
cat("\nwrote ", OUT, "\n", sep = "")
