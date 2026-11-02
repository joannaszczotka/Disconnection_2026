# 4_spont_fr_lmm.R
# Fig S8 baseline firing-rate stats, per region.
#
#   log2(FR) ~ state + (state | subject) + (1 | neuron_uid)
#
# Maximal-by-design random effects: each animal gets its own baseline AND its
# own W/N/R state effect, so between-animal heterogeneity in the state shift no
# longer leaks into the fixed-effect SEs. This stops the model from treating
# every neuron as an independent replicate of what is, in part, an animal-level
# manipulation (the source of the implausibly large z's in the old version).
# The neuron term carries the within-neuron pairing across states.
#
# Per region we fit a tiered random-effects structure and keep the most complex
# one that converges and is non-singular:
#   1. (state | subject) + (1 | neuron_uid)   -- full, correlated slopes
#   2. (1 | subject)      + (1 | neuron_uid)   -- intercepts only (fallback)
# The structure actually used is recorded in the `re_struct` column, so the
# methods section can report exactly which regions backed off.
#
# p-values use Satterthwaite df (lmerTest::contest1D) instead of a Wald-z normal
# approximation. This matters for the low-subject regions (CP, CS, PPT at n=3).
#
# Contrasts per region: NREM vs Wake, REM vs Wake, REM vs NREM.
#
# Reads:  data/r_stats/baseline_fr.csv
# Writes: data/r_stats/pvalues_figS8_fr_region.csv
#
# Run:   Rscript code/analysis/4_spont_fr_lmm.R
# Needs: lme4, lmerTest   (install.packages("lmerTest") if missing)

suppressMessages({
  library(lme4)
  library(lmerTest)   # masks lme4::lmer; required for Satterthwaite contests
})

get_script_dir <- function() {
  a <- commandArgs(trailingOnly = FALSE); m <- grep("^--file=", a, value = TRUE)
  if (length(m)) dirname(normalizePath(sub("^--file=", "", m[1]))) else getwd()
}
REPO_ROOT   <- normalizePath(file.path(get_script_dir(), "..", ".."))
source(file.path(REPO_ROOT, "code", "config.R")); .dp <- disco_paths(REPO_ROOT)  # variant-aware paths
.dc <- disco_cohort(REPO_ROOT)
R_STATS_DIR <- file.path(.dp$R_STATS)
INFILE      <- file.path(R_STATS_DIR, "baseline_fr.csv")
if (!file.exists(INFILE)) stop(sprintf("Not found: %s\n  Run export_baseline_fr.py first.", INFILE))

FR_FLOOR      <- 0.01    # firing-rate floor before log2
FLOOR_FLAG_AT <- 0.05    # flag a contrast if either involved state median <= this
MIN_SUBJECTS  <- 3

d <- read.csv(INFILE, stringsAsFactors = FALSE)
# Cohort: READ-TIME filter (DISCO_COHORT; see disco_cohort in config.R).
.n0 <- nrow(d); d <- d[.dc$in_cohort_sub(d$subject, d$session), ]
cat(sprintf("[cohort] %s  spont_fr: %d -> %d rows\n", .dc$COHORT, .n0, nrow(d)))
d$log2_fr    <- log2(pmax(d$firing_rate, FR_FLOOR))
d$state      <- factor(d$state, levels = c("W", "N", "R"))
d$subject    <- factor(d$subject)
d$neuron_uid <- factor(d$neuron_uid)

ctrl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))

# Try full slopes; fall back to intercepts-only if it fails to converge or
# comes back singular. Returns list(model, re_struct) or NULL.
fit_tiered <- function(dd) {
  m1 <- tryCatch(suppressMessages(suppressWarnings(
    lmer(log2_fr ~ state + (state | subject) + (1 | neuron_uid), dd, control = ctrl))),
    error = function(e) NULL)
  if (!is.null(m1) && !lme4::isSingular(m1, tol = 1e-4))
    return(list(model = m1, re_struct = "slopes"))
  m0 <- tryCatch(suppressMessages(suppressWarnings(
    lmer(log2_fr ~ state + (1 | subject) + (1 | neuron_uid), dd, control = ctrl))),
    error = function(e) NULL)
  if (!is.null(m0)) return(list(model = m0, re_struct = "intercepts"))
  NULL
}

# Satterthwaite test of a linear combination of fixed effects.
# spec is a named vector over coefficient names, e.g. c(stateR = 1, stateN = -1).
test_contrast <- function(m, spec) {
  cf <- names(lme4::fixef(m))
  L  <- setNames(numeric(length(cf)), cf)
  L[names(spec)] <- spec
  ct <- lmerTest::contest1D(m, L, ddf = "Satterthwaite")
  list(est = ct[["Estimate"]], se = ct[["Std. Error"]],
       df  = ct[["df"]],       t  = ct[["t value"]], p = ct[["Pr(>|t|)"]])
}

CONTRASTS <- list(
  "N vs W" = c(stateN =  1),
  "R vs W" = c(stateR =  1),
  "R vs N" = c(stateR =  1, stateN = -1)
)
STATES_IN <- list("N vs W" = c("N", "W"), "R vs W" = c("R", "W"), "R vs N" = c("R", "N"))

rows <- list()
for (reg in sort(unique(d$region))) {
  dd <- droplevels(d[d$region == reg, ])
  if (nlevels(dd$subject) < MIN_SUBJECTS) next
  ft <- fit_tiered(dd)
  if (is.null(ft)) { cat(sprintf("  %-6s no fit\n", reg)); next }
  m <- ft$model

  medW <- median(dd$firing_rate[dd$state == "W"], na.rm = TRUE)
  medN <- median(dd$firing_rate[dd$state == "N"], na.rm = TRUE)
  medR <- median(dd$firing_rate[dd$state == "R"], na.rm = TRUE)
  medmap <- c(W = medW, N = medN, R = medR)

  for (label in names(CONTRASTS)) {
    r  <- test_contrast(m, CONTRASTS[[label]])
    st <- STATES_IN[[label]]
    rows[[length(rows) + 1L]] <- data.frame(
      region = reg, family = dd$family[1], contrast = label,
      log2_fold = round(r$est, 3), se = round(r$se, 3), t = round(r$t, 2),
      df = round(r$df, 1), p_raw = r$p,
      n_neurons = nlevels(dd$neuron_uid), n_subjects = nlevels(dd$subject),
      med_W = round(medW, 2), med_N = round(medN, 2), med_R = round(medR, 2),
      re_struct  = ft$re_struct,
      floor_flag = unname(min(medmap[st]) <= FLOOR_FLAG_AT),
      stringsAsFactors = FALSE)
  }
}

res <- do.call(rbind, rows); rownames(res) <- NULL
res$q_fdr <- NA_real_
for (ct in unique(res$contrast)) {
  mk <- res$contrast == ct
  res$q_fdr[mk] <- p.adjust(res$p_raw[mk], method = "BH")
}
res$stars <- ifelse(res$q_fdr < .001, "***", ifelse(res$q_fdr < .01, "**",
             ifelse(res$q_fdr < .05, "*", "n.s.")))
res <- res[order(res$contrast, res$family, res$region), ]

out <- file.path(R_STATS_DIR, "pvalues_figS8_fr_region.csv")
write.csv(res, out, row.names = FALSE)

for (ct in c("N vs W", "R vs W", "R vs N")) {
  s <- res[res$contrast == ct, ]
  cat(sprintf("%s: %d/%d regions sig (q<.05)\n", ct, sum(s$stars != "n.s."), nrow(s)))
}
n_int <- round(sum(res$re_struct == "intercepts") / length(CONTRASTS))
cat(sprintf("RE fell back to intercepts in %d region(s)\n", n_int))
if (any(res$floor_flag))
  cat(sprintf("floor_flag set on %d region-contrast(s) (state median <= %.2f Hz)\n",
              sum(res$floor_flag), FLOOR_FLAG_AT))
cat(sprintf("saved: %s\n", out))