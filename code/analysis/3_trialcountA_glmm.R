# 3_trialcountA_glmm.R
# Formal test of the trial-count control (Fig S7A): does state predict
# responsiveness after adjusting for trial count? 
#
#   responder ~ state + log2(n_trials)
#               + (1 | neuron_uid) + (1 | subject) + (1 + state | probe_stim)
#
#   - All neuron x state x stimulus records (data/r_stats/neuron_responders_trialcount.csv).
#   - log2(n_trials) covariate partials out detection power; its (positive)
#     coefficient quantifies the trial-count effect. The state contrasts are
#     therefore the state effect at fixed trial count.
#   - (1 | neuron_uid): the same neurons contribute to each state, so a by-neuron
#     random intercept ties each neuron's rows together.
#   - Random slope for state on probe_stim (same rationale as the matched model):
#     SE reflects between-unit variability, not the neuron count.
#   - Also fits a state x log2(trials) interaction as a diagnostic: if the state
#     gap shrank at high trial counts (interaction), that would support a trial
#     artifact. Printed, not tabled.
#
# Writes: data/r_stats/pvalues_trialcount.csv
#
# Run: Rscript code/analysis/3_trialcountA_glmm.R

library(lme4)

get_script_dir <- function() {
  a <- commandArgs(trailingOnly = FALSE); m <- grep("^--file=", a, value = TRUE)
  if (length(m)) dirname(normalizePath(sub("^--file=", "", m[1]))) else getwd()
}
REPO_ROOT   <- normalizePath(file.path(get_script_dir(), "..", ".."))
source(file.path(REPO_ROOT, "code", "config.R")); .dp <- disco_paths(REPO_ROOT)  # variant-aware paths
.dc <- disco_cohort(REPO_ROOT)
R_STATS_DIR <- file.path(.dp$R_STATS)
INFILE      <- file.path(R_STATS_DIR, "neuron_responders_trialcount.csv")
if (!file.exists(INFILE)) stop(sprintf("Not found: %s\n  Run export_responders_trialcount.py first.", INFILE))

d <- read.csv(INFILE, stringsAsFactors = FALSE)
# Cohort: READ-TIME filter (DISCO_COHORT; see disco_cohort in config.R).
.n0 <- nrow(d); d <- d[.dc$in_cohort_sub(d$subject, d$session), ]
cat(sprintf("[cohort] %s  trialcountA: %d -> %d rows\n", .dc$COHORT, .n0, nrow(d)))
if (!"neuron_uid" %in% names(d))
  stop("neuron_responders_trialcount.csv needs a neuron_uid column ",
       "(add it in export_responders_trialcount.py, e.g. subject_expt_probe__probe__cluster).")
d$state      <- factor(d$state, levels = c("W", "N", "R"))
d$subject    <- factor(d$subject)
d$probe_stim <- factor(d$probe_stim)
d$neuron_uid <- factor(d$neuron_uid)
d$log2_trials <- log2(pmax(d$n_trials, 1))
# centre the covariate so the state contrasts are at the mean log-trials
d$log2_trials_c <- d$log2_trials - mean(d$log2_trials)
cat(sprintf("all units: %d rows, %d subjects, %d probe_stim, %d neurons\n",
            nrow(d), nlevels(d$subject), nlevels(d$probe_stim), nlevels(d$neuron_uid)))

# neuron-first ladder: keep the richest structure that converges, dropping the
# neuron intercept only if the heavier models fail (mirrors the responder model).
RE_LADDER <- c(
  "(1 | neuron_uid) + (1 | subject) + (1 + state | probe_stim)",  # richest
  "(1 | neuron_uid) + (1 + state | probe_stim)",
  "(1 | neuron_uid) + (1 | subject) + (1 | probe_stim)",
  "(1 | subject) + (1 + state | probe_stim)",                     # drop neuron
  "(1 + state | probe_stim)",
  "(1 | subject) + (1 | probe_stim)"
)
ctrl <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5))

fit_glmer <- function(fixed, re)
  tryCatch(suppressMessages(suppressWarnings(
    glmer(as.formula(paste(fixed, "+", re)), d, binomial, control = ctrl))),
    error = function(e) NULL)
ok <- function(m) {
  if (is.null(m)) return(FALSE)
  cf <- tryCatch(summary(m)$coefficients, error = function(e) NULL)
  if (is.null(cf) || !("stateR" %in% rownames(cf))) return(FALSE)
  se <- cf["stateR", "Std. Error"]
  is.null(m@optinfo$conv$lme4$messages) && is.finite(se) && se >= 0.001 && se <= 25
}

FIXED <- "is_resp ~ state + log2_trials_c"
m <- NULL; re_used <- NA
for (re in RE_LADDER) { cand <- fit_glmer(FIXED, re); if (ok(cand)) { m <- cand; re_used <- re; break } }
if (is.null(m)) { m <- glm(as.formula(FIXED), binomial, d); re_used <- "none (GLM)" }
cat(sprintf("fit: %s\n", re_used))

b <- if (inherits(m, "glmerMod")) lme4::fixef(m) else coef(m)
V <- as.matrix(vcov(m)); nm <- names(b)
row_for <- function(label, L) {
  Lv <- setNames(rep(0, length(b)), nm); for (k in names(L)) Lv[k] <- L[k]
  est <- sum(Lv * b); se <- sqrt(as.numeric(t(Lv) %*% V %*% Lv)); z <- est / se
  data.frame(term = label, beta = est, se = se, z = z, p_raw = 2 * pnorm(-abs(z)),
             stringsAsFactors = FALSE)
}
res <- rbind(
  row_for("REM vs Wake (trials adj.)",  c(stateR = 1)),
  row_for("REM vs NREM (trials adj.)",  c(stateR = 1, stateN = -1)),
  row_for("NREM vs Wake (trials adj.)", c(stateN = 1)),
  row_for("log2(trials)",               c(log2_trials_c = 1))
)
panel <- grepl("REM", res$term)                 # BH over the two REM contrasts
res$q_fdr <- NA_real_; res$q_fdr[panel] <- p.adjust(res$p_raw[panel], method = "BH")
star <- function(q) ifelse(is.na(q), "", ifelse(q < .001, "***", ifelse(q < .01, "**", ifelse(q < .05, "*", "n.s."))))
res$stars <- star(res$q_fdr)
res$re_used <- re_used
res$neuron_in_primary <- grepl("neuron_uid", re_used, fixed = TRUE)
res$analysis <- "trial-adjusted (all units)"

out <- file.path(R_STATS_DIR, "pvalues_trialcount.csv")
write.csv(res, out, row.names = FALSE)
cat("\n"); print(res[, c("term", "beta", "se", "z", "p_raw", "q_fdr", "stars")], row.names = FALSE)

# --- diagnostic: does the state gap depend on trial count? (interaction) ------
mi <- NULL
for (re in RE_LADDER) { cand <- fit_glmer("is_resp ~ state * log2_trials_c", re); if (ok(cand)) { mi <- cand; break } }
if (!is.null(mi)) {
  cf <- summary(mi)$coefficients
  cat("\nstate x log2(trials) interaction (diagnostic; small/ns => gap stable across trial counts):\n")
  for (t in c("stateN:log2_trials_c", "stateR:log2_trials_c"))
    if (t %in% rownames(cf))
      cat(sprintf("  %-22s beta=%.3f  z=%.2f  p=%.3g\n", t, cf[t, 1], cf[t, 3], cf[t, 4]))
}
cat(sprintf("\nsaved: %s\n", out))