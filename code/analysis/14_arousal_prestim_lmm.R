# 14_arousal_prestim_lmm.R
# Fig S27 panels B and C: pre-stimulus cortical firing on REM arousal trials.
#
#   B   log2(pre-stimulus population rate) ~ outcome + (outcome | animal) + (1 | sep)
#       one model per cortical area; contrast = arousal - asleep; BH-FDR across areas
#
#   C   log2(pre-stimulus population rate) ~ outcome * stim + (1 | animal) + (1 | sep)
#       one model per area, the arousal-asleep contrast taken WITHIN each stimulus via
#       emmeans; BH-FDR across the whole area x stimulus family
#
# WHY THIS REPLACES WHAT WAS THERE. figS27 drew its asterisks from
# scipy.stats.mannwhitneyu computed inside the figure: ten tests for panel B, up to
# thirty for panel C, none corrected and none respecting that trials nest within probes
# within animals. It was the last figure in the paper performing its own inference.
#
# WHY PANEL C IS ONE MODEL PER AREA RATHER THAN ONE PER CELL. Arousal trials are scarce
# -- 6 in VISl, 7 in MOp against 80 in SSp -- and a per-cell test simply fails where they
# are scarcest, which is why the published panel has grey "insufficient trials" cells.
# Fitting stimuli together within an area lets the cells borrow strength through the
# shared animal and probe terms, so a cell can be estimated where a standalone test
# cannot. Cells with no arousal trials at all remain unestimable and are reported NA.
#
# PANEL A NEEDS NOTHING. Arousal probability by modality within REM is already Table S1
# panel B, a binomial GLMM with BH-FDR. The figure should cite it, not recompute a
# chi-square.
#
# Random effects follow the same ladder as 4_spont_fr_lmm.R, keeping the richest
# structure that converges non-singular; the structure used is written to `re_struct`.
# p-values use Satterthwaite df.
#
# Reads:  data/r_stats/<artifact>/arousal_prestim/inputs/per_trial_region.csv
#           (code/preprocessing/stage_arousal_prestim_for_r.py)
# Writes: data/r_stats/<artifact>/arousal_prestim/arousal_prestim_contrasts.csv
#
# Run:   Rscript code/analysis/14_arousal_prestim_lmm.R
# Needs: lme4, lmerTest, emmeans

suppressPackageStartupMessages({
  library(lme4)
  library(lmerTest)
  library(emmeans)
})

get_script_dir <- function() {
  a <- commandArgs(trailingOnly = FALSE); m <- grep("^--file=", a, value = TRUE)
  if (length(m)) dirname(normalizePath(sub("^--file=", "", m[1]))) else getwd()
}
REPO_ROOT <- normalizePath(file.path(get_script_dir(), "..", ".."))
source(file.path(REPO_ROOT, "code", "config.R"))
.dp <- disco_paths(REPO_ROOT)
.dc <- disco_cohort(REPO_ROOT)

IN  <- file.path(.dp$R_STATS, "arousal_prestim", "inputs", "per_trial_region.csv")
OUT <- file.path(.dp$R_STATS, "arousal_prestim", "arousal_prestim_contrasts.csv")
dir.create(dirname(OUT), recursive = TRUE, showWarnings = FALSE)
if (!file.exists(IN)) stop(sprintf("Not found: %s\n  Run stage_arousal_prestim_for_r.py first.", IN))

d <- read.csv(IN, stringsAsFactors = FALSE)
.n0 <- nrow(d); d <- d[.dc$in_cohort_sub(d$animal, d$session), ]
cat(sprintf("[cohort] %s  arousal_prestim: %d -> %d rows\n", .dc$COHORT, .n0, nrow(d)))

for (b in c("in_panel_c", "in_panel_bc")) d[[b]] <- as.logical(d[[b]])
d$outcome <- factor(d$outcome, levels = c("asleep", "arousal"))   # asleep = reference
d$animal  <- factor(d$animal); d$sep <- factor(d$sep); d$stim <- factor(d$stim)
AREAS <- c("VISp","VISl","VISam","VISa","VISpm","SSp","MOp","MOs","ACA","RSP")
MIN_AROUSAL <- 3     # below this a contrast is not attempted, and is reported as NA

ctrl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))

fit_ladder <- function(dd, form_list) {
  for (nm in names(form_list)) {
    m <- suppressWarnings(tryCatch(lmer(as.formula(form_list[[nm]]), dd, control = ctrl),
                                   error = function(e) NULL))
    if (!is.null(m) && !lme4::isSingular(m, tol = 1e-4)) return(list(m = m, re = nm))
  }
  list(m = NULL, re = "FAILED")
}

res <- list()

# ── panel B: one model per area ────────────────────────────────────────────
for (a in AREAS) {
  dd <- droplevels(d[d$region == a & d$in_panel_bc, ])
  n_ar <- sum(dd$outcome == "arousal")
  if (n_ar < MIN_AROUSAL || nlevels(dd$animal) < 3) {
    res[[length(res)+1]] <- data.frame(panel="B", region=a, stim="ALL", n=nrow(dd),
      n_arousal=n_ar, n_animals=nlevels(dd$animal), re_struct="insufficient",
      estimate=NA, se=NA, df=NA, stat=NA, p=NA); next
  }
  f <- fit_ladder(dd, list(
    "(outcome|animal)+(1|sep)" = "log2_pre ~ outcome + (outcome | animal) + (1 | sep)",
    "(1|animal)+(1|sep)"       = "log2_pre ~ outcome + (1 | animal) + (1 | sep)",
    "(1|animal)"               = "log2_pre ~ outcome + (1 | animal)"))
  if (is.null(f$m)) {
    res[[length(res)+1]] <- data.frame(panel="B", region=a, stim="ALL", n=nrow(dd),
      n_arousal=n_ar, n_animals=nlevels(dd$animal), re_struct="FAILED",
      estimate=NA, se=NA, df=NA, stat=NA, p=NA); next
  }
  L <- rep(0, length(fixef(f$m))); L[grep("^outcomearousal", names(fixef(f$m)))[1]] <- 1
  ct <- lmerTest::contest1D(f$m, L, ddf = "Satterthwaite")
  res[[length(res)+1]] <- data.frame(panel="B", region=a, stim="ALL", n=nrow(dd),
    n_arousal=n_ar, n_animals=nlevels(dd$animal), re_struct=f$re,
    estimate=ct[["Estimate"]], se=ct[["Std. Error"]], df=ct[["df"]],
    stat=ct[["t value"]], p=ct[["Pr(>|t|)"]])
  cat(sprintf("  B  %-6s %-26s n=%4d (%3d arousal)  b=%+.3f  p=%.3g\n",
              a, f$re, nrow(dd), n_ar, ct[["Estimate"]], ct[["Pr(>|t|)"]]))
}

# ── panel C: one model per area, contrast within each stimulus ─────────────
for (a in AREAS) {
  # panel C is the flash/click/puff grid only; panel B above pooled every stimulus
  dd <- droplevels(d[d$region == a & d$in_panel_bc & d$in_panel_c, ])
  if (sum(dd$outcome == "arousal") < MIN_AROUSAL || nlevels(dd$stim) < 2) next
  f <- fit_ladder(dd, list(
    "(1|animal)+(1|sep)" = "log2_pre ~ outcome * stim + (1 | animal) + (1 | sep)",
    "(1|animal)"         = "log2_pre ~ outcome * stim + (1 | animal)"))
  if (is.null(f$m)) next
  em <- suppressMessages(tryCatch(
    as.data.frame(contrast(emmeans(f$m, ~ outcome | stim), "revpairwise")),
    error = function(e) NULL))
  if (is.null(em)) next
  for (i in seq_len(nrow(em))) {
    st <- as.character(em$stim[i])
    n_ar <- sum(dd$outcome == "arousal" & dd$stim == st)
    res[[length(res)+1]] <- data.frame(panel="C", region=a, stim=st,
      n=sum(dd$stim == st), n_arousal=n_ar, n_animals=nlevels(dd$animal),
      re_struct=f$re, estimate=em$estimate[i], se=em$SE[i], df=em$df[i],
      stat=em$t.ratio[i], p=em$p.value[i])
  }
  cat(sprintf("  C  %-6s %-26s %d stimulus contrasts\n", a, f$re, nrow(em)))
}

# ── panel D: one model per anatomical family, unit-weighted ────────────────
# The figure forms a unit-weighted family rate per (animal, trial), takes each animal's
# median, then runs a paired Wilcoxon across animals. Here the trial x region rows are
# kept and weighted by n_units, so the weighting is preserved while animals and probes
# enter as random effects rather than being collapsed away first.
for (fm in c("cortex", "thalamus", "brainstem")) {
  dd <- droplevels(d[d$family == fm, ])
  n_ar <- sum(dd$outcome == "arousal")
  if (n_ar < MIN_AROUSAL) next
  f <- NULL
  for (nm in c("(outcome|animal)+(1|sep)", "(1|animal)+(1|sep)", "(1|animal)")) {
    fo <- switch(nm,
      "(outcome|animal)+(1|sep)" = "log2_pre ~ outcome + (outcome | animal) + (1 | sep)",
      "(1|animal)+(1|sep)"       = "log2_pre ~ outcome + (1 | animal) + (1 | sep)",
      "(1|animal)"               = "log2_pre ~ outcome + (1 | animal)")
    m <- suppressWarnings(tryCatch(
      lmer(as.formula(fo), dd, weights = dd$n_units, control = ctrl),
      error = function(e) NULL))
    if (!is.null(m) && !lme4::isSingular(m, tol = 1e-4)) { f <- list(m = m, re = nm); break }
  }
  if (is.null(f)) next
  L <- rep(0, length(fixef(f$m))); L[grep("^outcomearousal", names(fixef(f$m)))[1]] <- 1
  ct <- lmerTest::contest1D(f$m, L, ddf = "Satterthwaite")
  res[[length(res)+1]] <- data.frame(panel="D", region=fm, stim="ALL", n=nrow(dd),
    n_arousal=n_ar, n_animals=nlevels(dd$animal), re_struct=f$re,
    estimate=ct[["Estimate"]], se=ct[["Std. Error"]], df=ct[["df"]],
    stat=ct[["t value"]], p=ct[["Pr(>|t|)"]])
  cat(sprintf("  D  %-10s %-26s n=%5d (%3d arousal)  b=%+.3f  p=%.3g\n",
              fm, f$re, nrow(dd), n_ar, ct[["Estimate"]], ct[["Pr(>|t|)"]]))
}

res <- do.call(rbind, res)

# BH-FDR within each panel: panel B is the family of areas, panel C the family of
# area x stimulus cells. Cells that could not be estimated carry NA and are excluded
# from the correction rather than counted as non-significant.
res$q_fdr <- NA_real_
for (pn in unique(res$panel)) {
  mk <- res$panel == pn & is.finite(res$p)
  res$q_fdr[mk] <- p.adjust(res$p[mk], method = "BH")
}
res$contrast <- "arousal - asleep"
write.csv(res, OUT, row.names = FALSE)
cat("\nwrote ", OUT, "\n", sep = "")
print(res[res$panel == "B", c("region","n","n_arousal","re_struct","estimate","p","q_fdr")],
      row.names = FALSE, digits = 3)
cat(sprintf("\npanel C: %d cells, %d estimable, %d significant after FDR\n",
            sum(res$panel == "C"), sum(res$panel == "C" & is.finite(res$p)),
            sum(res$panel == "C" & is.finite(res$q_fdr) & res$q_fdr < .05)))
