# 3_trialcountB_glmm.R
# Fig S6 panel B in the SAME neuron-level binomial GLMM framework as Fig 2,
# replacing the Wilcoxon signed-rank test.
#
#   is_resp ~ state + (1 | subject) + (1 + state | probe_stim)
#
#   - matched-power subset: data/r_stats/neuron_responders_matched.csv
#     (probe x stim combos with all three states >= 20 trials).
#   - RANDOM SLOPE for state on probe_stim: the contrast SE then reflects
#     between-unit variability in the state effect (i.e. inference is over the
#     ~66 matched units, not the ~12k neurons). Intercept-only random effects
#     here are strongly anti-conservative (they borrow precision from every
#     neuron) and are kept only as a last-resort fallback.
#   - (1 | subject) handles higher-level clustering (subject too few -- 7 -- to
#     support a subject-level slope).
#   - On non-convergence, random effects are simplified in order, then plain GLM.
#   - Reports REM vs Wake and REM vs NREM (the panel-B comparisons), plus
#     NREM vs Wake, as linear combinations of the fixed effects (GLMM or GLM).
#
# Writes: data/r_stats/pvalues_figS6_matched.csv   (source for the supp table)
#
# Run: Rscript code/analysis/3_trialcountB_glmm.R

library(lme4)

get_script_dir <- function() {
  a <- commandArgs(trailingOnly = FALSE); m <- grep("^--file=", a, value = TRUE)
  if (length(m)) dirname(normalizePath(sub("^--file=", "", m[1]))) else getwd()
}
REPO_ROOT   <- normalizePath(file.path(get_script_dir(), "..", ".."))
source(file.path(REPO_ROOT, "code", "config.R")); .dp <- disco_paths(REPO_ROOT)  # variant-aware paths
.dc <- disco_cohort(REPO_ROOT)
R_STATS_DIR <- file.path(.dp$R_STATS)
INFILE      <- file.path(R_STATS_DIR, "neuron_responders_matched.csv")
if (!file.exists(INFILE)) stop(sprintf("Not found: %s\n  Run export_matched_responders.py first.", INFILE))

d <- read.csv(INFILE, stringsAsFactors = FALSE)
# Cohort: READ-TIME filter (DISCO_COHORT; see disco_cohort in config.R).
.n0 <- nrow(d); d <- d[.dc$in_cohort_sub(d$subject, d$session), ]
cat(sprintf("[cohort] %s  trialcountB: %d -> %d rows\n", .dc$COHORT, .n0, nrow(d)))
d$state      <- factor(d$state, levels = c("W", "N", "R"))   # W = reference
d$subject    <- factor(d$subject)
d$probe_stim <- factor(d$probe_stim)
cat(sprintf("matched subset: %d rows, %d subjects, %d probe_stim units\n",
            nrow(d), nlevels(d$subject), nlevels(d$probe_stim)))

RE_LADDER <- c(
  "(1 | subject) + (1 + state | probe_stim)",
  "(1 + state | probe_stim)",
  "(1 | subject) + (1 | probe_stim)"          # anti-conservative; last resort
)
ctrl <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5))

fit_glmer <- function(re)
  tryCatch(suppressMessages(suppressWarnings(
    glmer(as.formula(paste("is_resp ~ state +", re)), d, binomial, control = ctrl))),
    error = function(e) NULL)

ok <- function(m) {
  if (is.null(m)) return(FALSE)
  cf <- tryCatch(summary(m)$coefficients, error = function(e) NULL)
  if (is.null(cf) || !("stateR" %in% rownames(cf))) return(FALSE)
  se <- cf["stateR", "Std. Error"]
  is.null(m@optinfo$conv$lme4$messages) && is.finite(se) && se >= 0.001 && se <= 25
}

m <- NULL; re_used <- NA
for (re in RE_LADDER) { cand <- fit_glmer(re); if (ok(cand)) { m <- cand; re_used <- re; break } }
if (is.null(m)) { m <- glm(is_resp ~ state, binomial, d); re_used <- "none (GLM)" }
cat(sprintf("fit: %s\n", re_used))

# diagnostic: between-unit SD of the state effect (only if a slope model was used)
if (inherits(m, "glmerMod")) {
  vc <- tryCatch(as.data.frame(VarCorr(m)), error = function(e) NULL)
  if (!is.null(vc)) {
    sl <- vc[vc$grp == "probe_stim" & grepl("^state", vc$var1) & is.na(vc$var2), ]
    if (nrow(sl)) for (i in seq_len(nrow(sl)))
      cat(sprintf("  between-probe_stim SD of %s effect: %.3f\n", sl$var1[i], sl$sdcor[i]))
  }
}

b  <- if (inherits(m, "glmerMod")) lme4::fixef(m) else coef(m)
V  <- as.matrix(vcov(m))
nm <- names(b)

contrast_row <- function(label, L) {
  Lv <- setNames(rep(0, length(b)), nm)
  for (k in names(L)) Lv[k] <- L[k]
  est <- sum(Lv * b); se <- sqrt(as.numeric(t(Lv) %*% V %*% Lv)); z <- est / se
  data.frame(contrast = label, beta = est, se = se, z = z,
             p_raw = 2 * pnorm(-abs(z)), stringsAsFactors = FALSE)
}

res <- rbind(
  contrast_row("REM vs Wake",  c(stateR = 1)),
  contrast_row("REM vs NREM",  c(stateR = 1, stateN = -1)),
  contrast_row("NREM vs Wake", c(stateN = 1))
)

panel <- res$contrast %in% c("REM vs Wake", "REM vs NREM")
res$q_fdr <- NA_real_
res$q_fdr[panel] <- p.adjust(res$p_raw[panel], method = "BH")
star <- function(q) ifelse(is.na(q), "", ifelse(q < .001, "***", ifelse(q < .01, "**", ifelse(q < .05, "*", "n.s."))))
res$stars   <- star(res$q_fdr)
res$re_used <- re_used
res$method  <- "matched_neuron_binomial_GLMM"

pct <- function(s) round(100 * mean(d$is_resp[d$state == s]), 2)
res$pct_W <- pct("W"); res$pct_N <- pct("N"); res$pct_R <- pct("R")
res$n_W <- sum(d$state == "W"); res$n_N <- sum(d$state == "N"); res$n_R <- sum(d$state == "R")
res$n_subjects   <- nlevels(d$subject)
res$n_probe_stim <- nlevels(d$probe_stim)

out <- file.path(R_STATS_DIR, "pvalues_figS6_matched.csv")
write.csv(res, out, row.names = FALSE)
cat("\n"); print(res[, c("contrast", "beta", "se", "z", "p_raw", "q_fdr", "stars")], row.names = FALSE)
cat(sprintf("\nresponder fraction (matched subset): W %.1f%%, N %.1f%%, R %.1f%%\n",
            res$pct_W[1], res$pct_N[1], res$pct_R[1]))
cat(sprintf("saved: %s\n", out))