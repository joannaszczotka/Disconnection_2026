# 17_brainstem_ei_lmm.R
# Table S12 / fig. S26 stats: spontaneous firing of CCG-typed brainstem neurons across
# vigilance states, by excitatory/inhibitory type.
#
#   log2(FR) ~ state * ei + (state | subject) + (1 | neuron_uid)
#
# THE CLAIM THIS TESTS. The manuscript states that inhibitory brainstem neurons show no
# preferential increase in firing during REM sleep, either relative to wakefulness or
# compared with excitatory neurons, across individual brainstem nuclei. Until this script
# existed that claim had no model behind it anywhere in the repo: figS26 draws rates and
# runs no inference, and nothing in code/analysis/ read ei_labels_ccg.
#
# THE PRIMARY TEST IS THE INTERACTION, "R vs W: inh vs exc". Whether inhibitory neurons
# change MORE than excitatory ones from wake to REM. The two marginal rows (R vs W within
# each type) are reported alongside because a reader needs them to interpret the
# interaction, but the preferential-increase claim is the interaction and nothing else.
#
# IT IS A NULL CLAIM, SO READ THE INTERVAL, NOT THE p. A non-significant interaction on
# its own is not evidence of absence. Every row therefore carries a 95% CI in log2 units,
# and the printout states the CI for the primary test explicitly. Quote the interval.
# 1 log2 unit = a doubling; an interval inside roughly +/-0.3 excludes anything a reader
# would call a "preferential increase".
#
# ──────────────────────────────────────────────────────────────────────────────
# WHY THIS MODEL IS NOT CIRCULAR, UNLIKE 16_snr_rem_direction_lmm.R
#
# Script 16 carries a long warning because its groups are DEFINED by sign(REM - Wake), so
# every R-vs-W row there is circular by construction. Nothing of the kind applies here.
# The E/I label comes from monosynaptic peaks and troughs in cross-correlograms between
# PAIRS of neurons (build_ei_labels_ccg.py), computed over the whole recording. It is a
# property of spike timing, not of either neuron's rate in any state. Grouping variable
# and outcome are measured independently, so every contrast below is clean and the whole
# set enters the FDR family.
#
# WHAT THIS CANNOT RULE OUT, and the table says so. Only ~6% of brainstem neurons are
# CCG-typable at all, and trough detection is censored at low rates: a CCG trough is
# bounded below by the coincidence density while a peak is not, so 43.1% of pairs cannot
# yield an inhibitory label (code/controls/ccg_detectability_censoring.py). The typed
# sample is therefore not a random sample of brainstem neurons, and a null here is a null
# about typable neurons. That belongs in the legend.
#
# INPUT   <r_stats>/brainstem_ei/inputs/per_neuron_state.csv
#           (code/preprocessing/stage_brainstem_ei_for_r.py)
# OUTPUT  <r_stats>/brainstem_ei/brainstem_ei_contrasts.csv
#
# Usage:
#   DISCO_ARTIFACT=masked DISCO_COHORT=standard Rscript code/analysis/17_brainstem_ei_lmm.R

suppressMessages({
  library(lme4)
  library(lmerTest)
})

get_script_dir <- function() {
  a <- commandArgs(trailingOnly = FALSE); m <- grep("^--file=", a, value = TRUE)
  if (length(m)) dirname(normalizePath(sub("^--file=", "", m[1]))) else getwd()
}
REPO_ROOT <- normalizePath(file.path(get_script_dir(), "..", ".."))
source(file.path(REPO_ROOT, "code", "config.R"))
.dp <- disco_paths(REPO_ROOT)
.dc <- disco_cohort(REPO_ROOT)
R_STATS_DIR <- .dp$R_STATS
OUT_DIR <- file.path(R_STATS_DIR, "brainstem_ei")
INFILE  <- file.path(OUT_DIR, "inputs", "per_neuron_state.csv")
if (!file.exists(INFILE))
  stop(sprintf("Not found: %s\n  Run code/preprocessing/stage_brainstem_ei_for_r.py first.",
               INFILE))

FR_FLOOR <- 0.01     # same floor as 4_spont_fr_lmm.R and 16, applied before log2
MIN_PER_TYPE <- 8    # a nucleus needs this many of EACH type to be fitted on its own

d <- read.csv(INFILE, stringsAsFactors = FALSE)
# The stager already applied DISCO_COHORT. Re-applying is a no-op that catches a CSV
# staged under a different cohort than this run asks for.
.n0 <- nrow(d); d <- d[.dc$in_cohort_sub(d$subject, d$experiment), ]
cat(sprintf("[cohort] %s  brainstem_ei: %d -> %d rows\n", .dc$COHORT, .n0, nrow(d)))

# 'ambiguous' is a third CCG outcome, not a middle category. It is excluded from the
# contrast and its count is reported, rather than being silently folded into either side.
n_amb <- length(unique(d$neuron_uid[d$ei == "ambiguous"]))
d <- d[d$ei %in% c("excitatory", "inhibitory"), ]

d$log2_fr    <- log2(pmax(d$firing_rate, FR_FLOOR))
d$state      <- factor(d$state, levels = c("W", "N", "R"))
d$ei         <- factor(d$ei,    levels = c("excitatory", "inhibitory"))  # exc = reference
d$subject    <- factor(d$subject)
d$neuron_uid <- factor(d$neuron_uid)
d$region     <- factor(d$region)

w <- d[d$state == "W", ]
n_units <- table(w$ei)
cat(sprintf("units: excitatory %d | inhibitory %d | ambiguous %d (excluded) | animals %d | nuclei %d\n",
            n_units[["excitatory"]], n_units[["inhibitory"]], n_amb,
            nlevels(droplevels(d$subject)), nlevels(droplevels(d$region))))

ctrl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))

fit_tiered <- function(dd) {
  dd <- droplevels(dd)
  m2 <- tryCatch(suppressMessages(suppressWarnings(
    lmer(log2_fr ~ state * ei + (state | subject) + (1 | neuron_uid), dd, control = ctrl))),
    error = function(e) NULL)
  if (!is.null(m2) && !lme4::isSingular(m2, tol = 1e-4))
    return(list(model = m2, re_struct = "state|subject + 1|neuron"))
  m1 <- tryCatch(suppressMessages(suppressWarnings(
    lmer(log2_fr ~ state * ei + (1 | subject) + (1 | neuron_uid), dd, control = ctrl))),
    error = function(e) NULL)
  if (!is.null(m1) && !lme4::isSingular(m1, tol = 1e-4))
    return(list(model = m1, re_struct = "1|subject + 1|neuron"))
  m0 <- tryCatch(suppressMessages(suppressWarnings(
    lmer(log2_fr ~ state * ei + (1 | neuron_uid), dd, control = ctrl))),
    error = function(e) NULL)
  if (!is.null(m0)) return(list(model = m0, re_struct = "1|neuron (subject dropped)"))
  NULL
}

test_contrast <- function(m, spec) {
  cf <- names(lme4::fixef(m))
  L  <- setNames(numeric(length(cf)), cf)
  miss <- setdiff(names(spec), cf)
  if (length(miss)) return(NULL)
  L[names(spec)] <- spec
  ct <- lmerTest::contest1D(m, L, ddf = "Satterthwaite")
  est <- ct[["Estimate"]]; se <- ct[["Std. Error"]]; df <- ct[["df"]]
  crit <- qt(0.975, df)
  list(est = est, se = se, df = df, t = ct[["t value"]], p = ct[["Pr(>|t|)"]],
       lo = est - crit * se, hi = est + crit * se)
}

# All rows are clean (see the circularity note in the header), so all enter the FDR family.
# The interaction rows are the test; the marginal rows are context for reading it.
CONTRASTS <- list(
  list(label = "R vs W | excitatory", spec = c(stateR = 1), kind = "marginal"),
  list(label = "R vs W | inhibitory",
       spec = c(stateR = 1, `stateR:eiinhibitory` = 1), kind = "marginal"),
  list(label = "R vs W: inh vs exc",
       spec = c(`stateR:eiinhibitory` = 1), kind = "interaction"),
  list(label = "N vs W | excitatory", spec = c(stateN = 1), kind = "marginal"),
  list(label = "N vs W | inhibitory",
       spec = c(stateN = 1, `stateN:eiinhibitory` = 1), kind = "marginal"),
  list(label = "N vs W: inh vs exc",
       spec = c(`stateN:eiinhibitory` = 1), kind = "interaction"),
  list(label = "Wake: inh vs exc", spec = c(eiinhibitory = 1), kind = "level")
)

run_scope <- function(dd, scope, region_label) {
  ft <- fit_tiered(dd)
  if (is.null(ft)) {
    cat(sprintf("  [skip] %s: no random structure converged\n", region_label)); return(NULL)
  }
  ww <- dd[dd$state == "W", ]
  rows <- lapply(CONTRASTS, function(cc) {
    r <- test_contrast(ft$model, cc$spec)
    if (is.null(r)) return(NULL)
    data.frame(
      scope = scope, region = region_label, contrast = cc$label, kind = cc$kind,
      log2_fold = round(r$est, 4), se = round(r$se, 4),
      ci_lo = round(r$lo, 4), ci_hi = round(r$hi, 4),
      t = round(r$t, 2), df = round(r$df, 1), p_raw = r$p,
      n_exc = sum(ww$ei == "excitatory"), n_inh = sum(ww$ei == "inhibitory"),
      n_subjects = nlevels(droplevels(dd$subject)),
      re_struct = ft$re_struct, cohort = .dc$COHORT, artifact = .dp$ARTIFACT,
      stringsAsFactors = FALSE)
  })
  do.call(rbind, Filter(Negate(is.null), rows))
}

# ──────────────────────────────────────────────────────────────────────────────
# THE FLOOR IS NOT NEUTRAL HERE, AND IT DECIDES THE SIGN. Found 2026-11-03.
#
# log2 of a floored rate is log2(0.01) = -6.64, an arbitrary number set by FR_FLOOR
# rather than by the data. In this sample 13% of excitatory neurons fall to the floor in
# REM against 0.8% of inhibitory ones, so the floored tail pulls the excitatory MEAN
# negative while the typical excitatory neuron goes UP:
#
#   excitatory   mean log2(R/W) -0.455   median +0.075
#   inhibitory   mean log2(R/W) -0.060   median +0.133
#
# A rate model on floored data is therefore silently testing "how many neurons went
# silent", with a magnitude that would halve if FR_FLOOR were 0.1. That is not the
# question the manuscript asks, and the two questions are reported separately:
#
#   RATE      pooled_measurable -- neurons above FLOOR_MEAS in all three states, so no
#             floored value enters the fit and the estimate means what it says.
#   SILENCING a binomial test on P(silent in REM) by type, which is where the floored
#             neurons belong and where they are informative rather than distorting.
#
# The `pooled` rows are kept for transparency and flagged; do not quote them as rates.
FLOOR_MEAS <- 0.05

silent_tab <- function(dd, st) {
  s <- dd[dd$state == st, ]
  tapply(s$firing_rate <= FR_FLOOR, droplevels(s$ei), mean)
}
sil_R <- silent_tab(d, "R"); sil_W <- silent_tab(d, "W")
cat(sprintf("\n[floor] silent (<=%.2f Hz): wake exc %.1f%% inh %.1f%% | REM exc %.1f%% inh %.1f%%\n",
            FR_FLOOR, 100 * sil_W[["excitatory"]], 100 * sil_W[["inhibitory"]],
            100 * sil_R[["excitatory"]], 100 * sil_R[["inhibitory"]]))

# Binomial test on going silent in REM, by type. This is the floored tail's real content.
sr <- d[d$state == "R", ]
tb <- table(droplevels(sr$ei), sr$firing_rate <= FR_FLOOR)
ft_sil <- fisher.test(tb)
cat(sprintf("[floor] P(silent in REM) inh vs exc: OR %.3f, 95%% CI [%.3f, %.3f], p = %.3g\n",
            ft_sil$estimate, ft_sil$conf.int[1], ft_sil$conf.int[2], ft_sil$p.value))

cat("\nfitting pooled (floored -- reported but not to be quoted as a rate)...\n")
res <- run_scope(d, "pooled", "ALL")

# Measurable subset: above the floor in every state, so no arbitrary value enters.
meas <- tapply(d$firing_rate, d$neuron_uid, function(x) all(x > FLOOR_MEAS))
d_meas <- d[d$neuron_uid %in% names(meas)[meas], ]
wm <- d_meas[d_meas$state == "W", ]
cat(sprintf("fitting pooled_measurable (>%.2f Hz in all states): %d exc, %d inh retained of %d, %d\n",
            FLOOR_MEAS, sum(wm$ei == "excitatory"), sum(wm$ei == "inhibitory"),
            n_units[["excitatory"]], n_units[["inhibitory"]]))
res <- rbind(res, run_scope(d_meas, "pooled_measurable", "ALL"))

# Per nucleus. "across individual brainstem nuclei" is part of the claim, so the model has
# to be fitted per nucleus rather than asserted from the pooled fit. Nuclei below
# MIN_PER_TYPE of either type are not fitted and are listed, so the coverage is explicit.
cat("fitting per nucleus...\n")
skipped <- c()
for (rg in levels(droplevels(d_meas$region))) {
  dd <- d_meas[d_meas$region == rg, ]
  ww <- dd[dd$state == "W", ]
  ne <- sum(ww$ei == "excitatory"); ni <- sum(ww$ei == "inhibitory")
  if (ne < MIN_PER_TYPE || ni < MIN_PER_TYPE) {
    skipped <- c(skipped, sprintf("%s(e%d/i%d)", rg, ne, ni)); next
  }
  r <- run_scope(dd, "nucleus", rg)
  if (!is.null(r)) res <- rbind(res, r)
}
rownames(res) <- NULL
if (length(skipped))
  cat(sprintf("  not fitted (<%d of a type): %s\n", MIN_PER_TYPE,
              paste(skipped, collapse = ", ")))

# BH-FDR within kind, across scopes: the interaction family is the one the claim rests on,
# and correcting it against the marginal rows would be mixing two different questions.
res$q_fdr <- NA_real_
for (k in unique(res$kind)) {
  i <- res$kind == k
  res$q_fdr[i] <- p.adjust(res$p_raw[i], method = "BH")
}
res$stars <- ifelse(res$q_fdr < .001, "***",
             ifelse(res$q_fdr < .01,  "**",
             ifelse(res$q_fdr < .05,  "*", "n.s.")))

dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)
out <- file.path(OUT_DIR, "brainstem_ei_contrasts.csv")
write.csv(res, out, row.names = FALSE)

cat("\n== POOLED (floored = do not quote as a rate; measurable = quotable) ==\n")
print(res[res$scope %in% c("pooled", "pooled_measurable"),
          c("scope", "contrast", "log2_fold", "ci_lo", "ci_hi", "t", "q_fdr", "stars")],
      row.names = FALSE)

pr <- res[res$scope == "pooled_measurable" & res$contrast == "R vs W: inh vs exc", ]
cat(sprintf(
  "\nPRIMARY TEST (preferential increase of inhibitory neurons in REM):\n  log2 fold %.3f, 95%% CI [%.3f, %.3f], t(%.1f)=%.2f, q=%.3g %s\n",
  pr$log2_fold, pr$ci_lo, pr$ci_hi, pr$df, pr$t, pr$q_fdr, pr$stars))
cat("  This is a NULL claim: quote the interval, not the p-value.\n")

cat("\n== PER NUCLEUS, interaction only (R vs W: inh vs exc) ==\n")
pn <- res[res$scope == "nucleus" & res$contrast == "R vs W: inh vs exc", ]
pn <- pn[order(-(pn$n_exc + pn$n_inh)), ]
print(pn[, c("region", "n_exc", "n_inh", "log2_fold", "ci_lo", "ci_hi", "q_fdr", "stars")],
      row.names = FALSE)
cat(sprintf("\nnuclei with a significant preferential INCREASE in inhibitory neurons: %d/%d\n",
            sum(pn$q_fdr < .05 & pn$log2_fold > 0), nrow(pn)))
cat(sprintf("saved: %s\n", out))
