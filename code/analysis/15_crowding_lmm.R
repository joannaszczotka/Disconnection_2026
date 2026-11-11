# 15_crowding_lmm.R
# Fig S25: does crowding predict the loss of sensory discriminability in REM?
#
#   REM discriminability ~ C + wake discriminability + tier + wake latency
#                          + (1 | animal/session/probe)
#
# fitted twice, once with AUROC as the outcome and once with d', because the figure
# shows both and they are not redundant: AUROC is bounded and rank-based, d' is not.
#
# WHY THIS EXISTS. fig S25 carries the paper's crowding claim and its panels show
# medians, bootstrap CIs and a decile dose-response, but no inferential statistic. The
# supporting fit lived only inside rem_dprime.ipynb cell 36, in statsmodels, and was not
# part of the figure. Decile bins are for READING the shape; inference belongs on the
# continuous variable and must respect the nesting, because neuron-stimuli cluster
# within probe, session and animal.
#
# THE COVARIATES EARN THEIR PLACE:
#   wake discriminability  neurons that discriminate better in wake have more to lose;
#                          without it C could simply stand in for wake responsiveness
#   wake peak latency      late-responding neurons were the ones most affected in the
#                          NREM analysis, so it is a competing explanation
#   tier                   cortex and brainstem differ in both C and baseline rate
#
# Predictors are standardised, so the C coefficient reads as the change in REM
# discriminability per 1 SD of crowding, and the three are directly comparable.
#
# Random effects ladder, richest non-singular kept, structure recorded in `re_struct`:
#   1. (1 | animal/session/probe)
#   2. (1 | animal/session)
#   3. (1 | animal)
#
# Reads:  data/r_stats/<artifact>/crowding/inputs/per_neuron_stimulus.csv
#           (code/preprocessing/stage_crowding_for_r.py)
# Writes: data/r_stats/<artifact>/crowding/crowding_contrasts.csv
#
# Run:   Rscript code/analysis/15_crowding_lmm.R
# Needs: lme4, lmerTest

suppressPackageStartupMessages({ library(lme4); library(lmerTest) })

get_script_dir <- function() {
  a <- commandArgs(trailingOnly = FALSE); m <- grep("^--file=", a, value = TRUE)
  if (length(m)) dirname(normalizePath(sub("^--file=", "", m[1]))) else getwd()
}
REPO_ROOT <- normalizePath(file.path(get_script_dir(), "..", ".."))
source(file.path(REPO_ROOT, "code", "config.R"))
.dp <- disco_paths(REPO_ROOT); .dc <- disco_cohort(REPO_ROOT)

IN  <- file.path(.dp$R_STATS, "crowding", "inputs", "per_neuron_stimulus.csv")
OUT <- file.path(.dp$R_STATS, "crowding", "crowding_contrasts.csv")
dir.create(dirname(OUT), recursive = TRUE, showWarnings = FALSE)
if (!file.exists(IN)) stop(sprintf("Not found: %s\n  Run stage_crowding_for_r.py first.", IN))

d <- read.csv(IN, stringsAsFactors = FALSE)
.n0 <- nrow(d); d <- d[.dc$in_cohort_sub(d$animal, d$session), ]
cat(sprintf("[cohort] %s  crowding: %d -> %d rows\n", .dc$COHORT, .n0, nrow(d)))

z <- function(x) (x - mean(x, na.rm = TRUE)) / sd(x, na.rm = TRUE)
d$Cz <- z(d$Cidx); d$latz <- z(d$lat_ms)
d$tier <- factor(d$tier, levels = c("cortex", "brainstem"))
for (v in c("animal", "session", "probe")) d[[v]] <- factor(d[[v]])
cat(sprintf("  %d neuron-stimuli | %d animals | SD of C = %.2f\n",
            nrow(d), nlevels(d$animal), sd(d$Cidx, na.rm = TRUE)))

ctrl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
LADDER <- c("(1|animal/session/probe)" = "(1 | animal/session/probe)",
            "(1|animal/session)"       = "(1 | animal/session)",
            "(1|animal)"               = "(1 | animal)")

fit_one <- function(outcome, wake_cov) {
  dd <- d[is.finite(d[[outcome]]) & is.finite(d[[wake_cov]]) & is.finite(d$Cz), ]
  dd$Wz <- z(dd[[wake_cov]])
  has_lat <- mean(is.finite(dd$latz)) > 0.5
  if (has_lat) dd <- dd[is.finite(dd$latz), ]
  rhs <- paste("Cz + Wz + tier", if (has_lat) "+ latz" else "")
  for (nm in names(LADDER)) {
    form <- as.formula(paste(outcome, "~", rhs, "+", LADDER[[nm]]))
    m <- suppressWarnings(tryCatch(lmer(form, dd, control = ctrl), error = function(e) NULL))
    if (!is.null(m) && !lme4::isSingular(m, tol = 1e-4))
      return(list(m = m, re = nm, n = nrow(dd), lat = has_lat))
  }
  list(m = NULL, re = "FAILED", n = nrow(dd), lat = has_lat)
}

res <- list()

# ── part 1: does discriminability fall from wake to REM, within each tier? ──
# Panel Ei/Eii. The comparison is PAIRED: the same neuron-stimulus contributes a wake
# and a REM value, so the pairing is carried by a random intercept on the neuron-stimulus
# rather than by collapsing to a difference. Fitted over EVERY wake responder, not the
# C >= 0 crowding subset, because that is the population the violins show.
long <- rbind(
  data.frame(d[, c("animal","session","probe","cluster_ids","stimulus","tier")],
             outcome = "AUROC",  state = "wake", value = d$aW),
  data.frame(d[, c("animal","session","probe","cluster_ids","stimulus","tier")],
             outcome = "AUROC",  state = "REM",  value = d$aR),
  data.frame(d[, c("animal","session","probe","cluster_ids","stimulus","tier")],
             outcome = "dprime", state = "wake", value = d$dW),
  data.frame(d[, c("animal","session","probe","cluster_ids","stimulus","tier")],
             outcome = "dprime", state = "REM",  value = d$dR))
# d' is undefined where the baseline SD collapses: the raw column reaches 3.9e6 and a
# mean-based model on it returns coefficients of +108. Those rows are EXCLUDED rather
# than winsorised, on the stated rule that a d' built on a near-zero SD is not a
# measurement. AUROC is bounded and keeps every row.
SD_FLOOR <- 1e-3
.bad <- (!is.finite(d$sdW) | d$sdW < SD_FLOOR | !is.finite(d$sdR) | d$sdR < SD_FLOOR)
cat(sprintf("  d' rows excluded for SD < %.0e: %d of %d\n", SD_FLOOR, sum(.bad), nrow(d)))
long$value[long$outcome == "dprime" & rep(.bad, 2)] <- NA_real_

# Even after that, d' is heavy-tailed: it is mu_diff / sd with sd estimated from as few
# as five trials, so the extremes are small-sample artifacts rather than large effects
# (max 4,987 against a median of 0.59). The tail is WINSORISED at the 1st and 99th
# percentiles, pooled across states so the two are treated identically, and the rule is
# stated here rather than left to an axis limit as the figure does. AUROC is untouched:
# being bounded in [0,1] it has no such tail, which is why the paper computes both.
.dp <- long$value[long$outcome == "dprime"]
.lo <- quantile(.dp, 0.01, na.rm = TRUE); .hi <- quantile(.dp, 0.99, na.rm = TRUE)
cat(sprintf("  d' winsorised to [%.2f, %.2f]; %d values clipped\n", .lo, .hi,
            sum(.dp < .lo | .dp > .hi, na.rm = TRUE)))
long$value[long$outcome == "dprime"] <- pmin(pmax(.dp, .lo), .hi)

long$state <- factor(long$state, levels = c("wake", "REM"))
long$ns <- factor(paste(long$probe, long$cluster_ids, long$stimulus, sep = "|"))
for (v in c("animal","session","probe","tier")) long[[v]] <- factor(long[[v]])

for (oc in c("AUROC", "dprime")) {
  for (tr in levels(long$tier)) {
    dd <- droplevels(long[long$outcome == oc & long$tier == tr & is.finite(long$value), ])
    if (nrow(dd) < 100) next
    # EVERY rung is singular here, and that is a result rather than a failure: with two
    # observations per neuron-stimulus (wake, REM) a zero (1|ns) variance says the two
    # values are not correlated within a neuron, so there is no pairing to capture. A
    # variance estimated at the boundary still leaves the fixed effect interpretable, so
    # the last rung is accepted and flagged instead of the cell being dropped.
    f <- NULL; last <- NULL
    for (nm in c("(1|animal/session/probe)+(1|ns)", "(1|animal)+(1|ns)", "(1|ns)")) {
      fo <- switch(nm,
        "(1|animal/session/probe)+(1|ns)" = "value ~ state + (1|animal/session/probe) + (1|ns)",
        "(1|animal)+(1|ns)"               = "value ~ state + (1|animal) + (1|ns)",
        "(1|ns)"                          = "value ~ state + (1|ns)")
      m <- suppressWarnings(tryCatch(lmer(as.formula(fo), dd, control = ctrl),
                                     error = function(e) NULL))
      if (is.null(m)) next
      last <- list(m = m, re = paste0(nm, " [boundary]"))
      if (!lme4::isSingular(m, tol = 1e-4)) { f <- list(m=m, re=nm); break }
    }
    if (is.null(f)) f <- last
    if (is.null(f)) next
    L <- rep(0, length(fixef(f$m))); L[grep("^stateREM", names(fixef(f$m)))[1]] <- 1
    ct <- lmerTest::contest1D(f$m, L, ddf = "Satterthwaite")
    res[[length(res)+1]] <- data.frame(
      outcome = oc, term = paste0("state_REM_vs_wake:", tr),
      n = nrow(dd), n_animals = nlevels(dd$animal), re_struct = f$re,
      estimate = ct[["Estimate"]], se = ct[["Std. Error"]], df = ct[["df"]],
      stat = ct[["t value"]], p = ct[["Pr(>|t|)"]])
    cat(sprintf("  state  %-6s %-9s %-34s n=%6d  b=%+.4f  p=%.3g\n",
                oc, tr, f$re, nrow(dd), ct[["Estimate"]], ct[["Pr(>|t|)"]]))
  }
}

# ── part 2: does crowding predict the REM loss? ────────────────────────────
# Panel B must see the SAME d' as panel A. Until 2026-11-02 the SD floor and the
# winsorisation above were applied to `long` only, so this fit ran on raw dR/dW, where
# dW reaches 3.9e6. z(dW) was then a near-constant -- 99.7% of rows inside |z| = 0.1 --
# and the wake-discriminability covariate did no work at all. That covariate is in the
# model precisely so C cannot stand in for wake responsiveness, so its collapse made the
# reported C slope unadjusted while it was presented as adjusted. Same mask, same bounds
# as panel A, so the two panels are on identical footing rather than merely similar.
d$dR[.bad] <- NA_real_; d$dW[.bad] <- NA_real_
d$dR <- pmin(pmax(d$dR, .lo), .hi); d$dW <- pmin(pmax(d$dW, .lo), .hi)
cat(sprintf("  panel B d': %d rows floored out, winsorised to [%.2f, %.2f]\n",
            sum(.bad), .lo, .hi))

d <- d[d$in_crowding == 1, ]      # C >= 0, for the reason in the staging script
cat(sprintf("  crowding subset: %d of %d rows\n", nrow(d), .n0))
for (sp in list(list(y = "aR", w = "aW", lab = "AUROC"),
                list(y = "dR", w = "dW", lab = "dprime"))) {
  f <- fit_one(sp$y, sp$w)
  if (is.null(f$m)) { cat("  ", sp$lab, "FAILED\n"); next }
  co <- summary(f$m)$coefficients
  for (term in rownames(co)) {
    if (term == "(Intercept)") next
    res[[length(res) + 1]] <- data.frame(
      outcome = sp$lab, term = term, n = f$n, n_animals = nlevels(d$animal),
      re_struct = f$re, estimate = co[term, "Estimate"], se = co[term, "Std. Error"],
      df = co[term, "df"], stat = co[term, "t value"], p = co[term, "Pr(>|t|)"])
  }
  cat(sprintf("\n─── %s ~ %s  [%s, n=%d] ───\n", sp$y,
              paste("Cz + Wz + tier", if (f$lat) "+ latz" else ""), f$re, f$n))
  for (term in rownames(co)) if (term != "(Intercept)")
    cat(sprintf("   %-12s beta=%+.5f  SE=%.5f  t=%+7.2f  p=%.3g\n",
                term, co[term,1], co[term,2], co[term,4], co[term,5]))
}

res <- do.call(rbind, res)
# BH-FDR within each outcome's set of terms
res$q_fdr <- NA_real_
for (o in unique(res$outcome)) {
  mk <- res$outcome == o
  res$q_fdr[mk] <- p.adjust(res$p[mk], method = "BH")
}
write.csv(res, OUT, row.names = FALSE)
cat("\nwrote ", OUT, "\n", sep = "")
