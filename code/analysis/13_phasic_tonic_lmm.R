# 13_phasic_tonic_lmm.R
# Fig S26 statistics: tonic vs phasic REM, per anatomical family and pooled.
#
#   log2(pre-stimulus FR) ~ rem_class + (rem_class | subject) + (1 | neuron_uid)
#
# WHY THIS REPLACES WHAT WAS THERE. figS26 printed a P value on every panel from
# scipy.stats.ttest_1samp over animal-level differences: the data were collapsed to one
# paired value per animal before testing. That is conservative and defensible, but it is
# not the paper's framework, it discards the within-animal nesting, and the nine tests
# carried no FDR. Here the comparison is made at the grain it occurs at -- neuron x
# labelled REM trial -- with animals and neurons as random effects.
#
# Maximal-by-design random effects, as in 4_spont_fr_lmm.R: each animal gets its own
# baseline AND its own tonic->phasic effect, so between-animal heterogeneity in the
# sub-state shift does not leak into the fixed-effect SEs. The neuron term carries the
# within-neuron pairing across sub-states, since most neurons contribute trials of both.
#
# Tiered random-effects structure, keeping the most complex that converges non-singular:
#   1. (rem_class | subject) + (1 | neuron_uid)   -- full, correlated slopes
#   2. (1 | subject)         + (1 | neuron_uid)   -- intercepts only
#   3. (1 | neuron_uid)                           -- last resort, recorded as such
# The structure used is written to `re_struct` so the Methods can state which families
# backed off. BASAL_GANGLIA is the one to watch: 5 subjects in the published figure.
#
# p-values use Satterthwaite df (lmerTest::contest1D), not a Wald-z normal
# approximation, which matters at these subject counts.
#
# THREE OUTCOMES, THREE FAMILIES OF TESTS, FDR WITHIN EACH:
#   baseline   log2_pre   per anatomical family        -> panels B-F
#   increment  evoked - pre, pooled                    -> panel A
#   ongoer     binomial GLMM on is_ongoer, pooled      -> panel A
#
# Reads:  data/r_stats/<artifact>/phasic_tonic/inputs/per_neuron_trial.csv
#           (code/preprocessing/stage_phasic_tonic_for_r.py)
# Writes: data/r_stats/<artifact>/phasic_tonic/lmm_contrasts.csv
#
# Run:   Rscript code/analysis/13_phasic_tonic_lmm.R
# Needs: lme4, lmerTest

suppressPackageStartupMessages({
  library(lme4)
  library(lmerTest)   # masks lme4::lmer; required for Satterthwaite contests
})

get_script_dir <- function() {
  a <- commandArgs(trailingOnly = FALSE); m <- grep("^--file=", a, value = TRUE)
  if (length(m)) dirname(normalizePath(sub("^--file=", "", m[1]))) else getwd()
}
REPO_ROOT <- normalizePath(file.path(get_script_dir(), "..", ".."))
source(file.path(REPO_ROOT, "code", "config.R"))
.dp <- disco_paths(REPO_ROOT)   # variant- and artifact-aware paths
.dc <- disco_cohort(REPO_ROOT)

IN  <- file.path(.dp$R_STATS, "phasic_tonic", "inputs", "per_neuron_trial.csv")
OUT <- file.path(.dp$R_STATS, "phasic_tonic", "phasic_tonic_contrasts.csv")
dir.create(dirname(OUT), recursive = TRUE, showWarnings = FALSE)

cat("reading", IN, "\n")
d <- read.csv(IN, stringsAsFactors = FALSE)
# Cohort: READ-TIME filter, as in every other script here (DISCO_COHORT).
.n0 <- nrow(d); d <- d[.dc$in_cohort_sub(d$subject, d$sess), ]
cat(sprintf("[cohort] %s  phasic_tonic: %d -> %d rows\n", .dc$COHORT, .n0, nrow(d)))

for (b in c("is_ongoer", "is_newcomer", "is_persister"))     # belt and braces: a
  if (is.character(d[[b]])) d[[b]] <- as.integer(as.logical(d[[b]]))   # character
                                                                        # response kills glmer
d$rem_class  <- factor(d$rem_class, levels = c("tonic", "phasic"))   # tonic = reference
d$subject    <- factor(d$subject)
d$neuron_uid <- factor(d$neuron_uid)
cat(sprintf("  %s rows | %d neurons | %d subjects | %d families\n",
            format(nrow(d), big.mark = ","), nlevels(d$neuron_uid),
            nlevels(d$subject), length(unique(d$family))))

ctrl  <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
gctrl <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))

# ── fit the richest structure that converges non-singular ──────────────────
fit_ladder <- function(dd, yvar, use_binomial = FALSE) {
  # NOT named `binomial`: that shadows stats::binomial, so `family = binomial`
  # passes the logical TRUE and every fit fails -- silently, as a FAILED row.
  forms <- list(
    "(rem_class|subject)+(1|neuron_uid)" =
      paste0(yvar, " ~ rem_class + (rem_class | subject) + (1 | neuron_uid)"),
    "(1|subject)+(1|neuron_uid)" =
      paste0(yvar, " ~ rem_class + (1 | subject) + (1 | neuron_uid)"),
    "(1|neuron_uid)" =
      paste0(yvar, " ~ rem_class + (1 | neuron_uid)")
  )
  for (nm in names(forms)) {
    m <- suppressWarnings(tryCatch(
      if (use_binomial) glmer(as.formula(forms[[nm]]), dd,
                              family = stats::binomial(), control = gctrl)
      else          lmer(as.formula(forms[[nm]]), dd, control = ctrl),
      error = function(e) NULL))
    if (!is.null(m) && !lme4::isSingular(m, tol = 1e-4)) return(list(m = m, re = nm))
  }
  if (!is.null(m)) return(list(m = m, re = paste0(nm, " [SINGULAR]")))
  list(m = NULL, re = "FAILED")
}

# ── one contrast: phasic - tonic ───────────────────────────────────────────
contrast_pt <- function(f, use_binomial = FALSE) {
  m <- f$m
  if (is.null(m)) return(data.frame(estimate = NA, se = NA, df = NA, stat = NA, p = NA))
  if (use_binomial) {
    co <- summary(m)$coefficients
    rn <- grep("^rem_classphasic", rownames(co), value = TRUE)[1]
    data.frame(estimate = co[rn, 1], se = co[rn, 2], df = NA,
               stat = co[rn, 3], p = co[rn, 4])
  } else {
    L <- rep(0, length(fixef(m)))
    L[grep("^rem_classphasic", names(fixef(m)))[1]] <- 1
    ct <- lmerTest::contest1D(m, L, ddf = "Satterthwaite")
    data.frame(estimate = ct[["Estimate"]], se = ct[["Std. Error"]],
               df = ct[["df"]], stat = ct[["t value"]], p = ct[["Pr(>|t|)"]])
  }
}

res <- list()

# ── panels B-F: baseline rate, one model per anatomical family ─────────────
for (fam in sort(unique(d$family))) {
  dd <- d[d$family == fam, ]
  if (nrow(dd) < 50) next
  f <- fit_ladder(dd, "log2_pre")
  r <- contrast_pt(f)
  res[[length(res) + 1]] <- cbind(
    data.frame(outcome = "baseline_log2fr", family = fam,
               n_rows = nrow(dd), n_neurons = nlevels(droplevels(dd$neuron_uid)),
               n_subjects = nlevels(droplevels(dd$subject)), re_struct = f$re), r)
  cat(sprintf("  %-14s %-36s n=%7d  b=%+.3f  p=%.3g\n",
              fam, f$re, nrow(dd), r$estimate, r$p))
}

# ── panel A: pooled measures ───────────────────────────────────────────────
for (spec in list(list(y = "log2_pre",  lab = "prestim_log2fr", bin = FALSE),
                  list(y = "increment", lab = "evoked_increment", bin = FALSE),
                  list(y = "is_ongoer", lab = "ongoer_fraction", bin = TRUE))) {
  f <- fit_ladder(d, spec$y, use_binomial = spec$bin)
  r <- contrast_pt(f, use_binomial = spec$bin)
  res[[length(res) + 1]] <- cbind(
    data.frame(outcome = spec$lab, family = "ALL", n_rows = nrow(d),
               n_neurons = nlevels(d$neuron_uid), n_subjects = nlevels(d$subject),
               re_struct = f$re), r)
  cat(sprintf("  %-14s %-36s n=%7d  b=%+.3f  p=%.3g\n",
              spec$lab, f$re, nrow(d), r$estimate, r$p))
}

# ── panel A, AUROC: a different table and a different grain ────────────────
# rem_pt_dprime_table_pt4 holds one AUROC per neuron per sub-state at MATCHED trial
# counts, so there is no trial level and the pairing is carried by the neuron. It is far
# smaller than the per-trial table (369 neurons, 8 subjects) because the matching is
# strict, which is also why the richest random structure is unlikely to hold here.
AUR <- file.path(.dp$R_STATS, "phasic_tonic", "inputs", "auroc_per_neuron.csv")
if (file.exists(AUR)) {
  a <- read.csv(AUR, stringsAsFactors = FALSE)
  .na <- nrow(a); a <- a[.dc$in_cohort_sub(a$subject, a$sess), ]
  cat(sprintf("[cohort] %s  auroc: %d -> %d rows\n", .dc$COHORT, .na, nrow(a)))
  a$rem_class  <- factor(a$rem_class, levels = c("tonic", "phasic"))
  a$subject    <- factor(a$subject); a$neuron_uid <- factor(a$neuron_uid)
  f <- NULL; last <- NULL
  for (nm in c("(rem_class|subject)+(1|neuron_uid)", "(1|subject)+(1|neuron_uid)",
               "(1|neuron_uid)")) {
    fo <- switch(nm,
      "(rem_class|subject)+(1|neuron_uid)" = "auroc ~ rem_class + (rem_class|subject) + (1|neuron_uid)",
      "(1|subject)+(1|neuron_uid)"         = "auroc ~ rem_class + (1|subject) + (1|neuron_uid)",
      "(1|neuron_uid)"                     = "auroc ~ rem_class + (1|neuron_uid)")
    m <- suppressWarnings(tryCatch(lmer(as.formula(fo), a, control = ctrl),
                                   error = function(e) NULL))
    if (is.null(m)) next
    last <- list(m = m, re = paste0(nm, " [boundary]"))
    if (!lme4::isSingular(m, tol = 1e-4)) { f <- list(m = m, re = nm); break }
  }
  if (is.null(f)) f <- last
  if (!is.null(f)) {
    r <- contrast_pt(f)
    res[[length(res) + 1]] <- cbind(
      data.frame(outcome = "auroc_matched", family = "ALL", n_rows = nrow(a),
                 n_neurons = nlevels(droplevels(a$neuron_uid)),
                 n_subjects = nlevels(droplevels(a$subject)), re_struct = f$re), r)
    cat(sprintf("  %-14s %-36s n=%7d  b=%+.4f  p=%.3g\n",
                "auroc_matched", f$re, nrow(a), r$estimate, r$p))
  }
}

res <- do.call(rbind, res)

# BH-FDR within each outcome family: the five anatomical families are one family of
# tests; the pooled panel-A measures are each a single pre-specified comparison.
res$q_fdr <- NA_real_
mk <- res$outcome == "baseline_log2fr"
res$q_fdr[mk] <- p.adjust(res$p[mk], method = "BH")
res$q_fdr[!mk] <- res$p[!mk]

res$contrast <- "phasic - tonic"
write.csv(res, OUT, row.names = FALSE)
cat("\nwrote ", OUT, "\n", sep = "")
print(res[, c("outcome","family","n_subjects","re_struct","estimate","p","q_fdr")],
      row.names = FALSE, digits = 3)
