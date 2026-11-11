# 16_snr_rem_direction_lmm.R
# Fig. S29 stats: SNr spontaneous firing rate across states, by REM direction group.
#
#   log2(FR) ~ state * rem_dir + (state | subject) + (1 | neuron_uid)
#
# The subject slope term matters more here than almost anywhere else in the tree: SNr was
# recorded in 7 animals over 11 insertions and ONE animal contributes 63% of the units, so
# treating units as independent replicates would be reporting one animal's state effect
# with a 227-unit standard error. The neuron term carries the within-unit pairing across
# W/N/R. Random structure is a fixed ladder, most complex non-singular fit kept, recorded
# in `re_struct`:
#   1. (state | subject) + (1 | neuron_uid)   full, correlated state slopes per animal
#   2. (1 | subject)     + (1 | neuron_uid)   intercepts only
#   3. (1 | neuron_uid)                       drop subject (last resort, flagged)
#
# p-values: Satterthwaite df via lmerTest::contest1D. BH-FDR within the PRE-SPECIFIED
# family defined below -- and only over the rows that are inferentially meaningful.
#
# ─────────────────────────────────────────────────────────────────────────────
# SELECTION CIRCULARITY -- READ BEFORE QUOTING ANY ROW OF THE OUTPUT
#
# The two groups are DEFINED by sign(REM - Wake) per unit. So:
#
#   * every "R vs W" row is circular by construction. REM-down units have REM < Wake
#     with probability 1 because that is what put them in the group. The model will
#     return an astronomically small p and it means nothing. These rows are written out
#     for completeness with selection = "circular", EXCLUDED from the FDR family, and
#     their stars forced to NA. Do not put them in a legend.
#
#   * the "N vs W" rows are NOT selection-determined -- NREM plays no part in the group
#     definition -- but they are not fully clean either: the contrast shares the Wake
#     term with the selection variable, so a unit whose Wake rate is high by measurement
#     noise is pushed towards REM-down AND towards NREM-down together. These rows carry
#     selection = "shared_wake_term". The effect is a regression-to-the-mean bias toward
#     the reported direction, so they are a CEILING on the group difference, not an
#     unbiased estimate.
#
#   * the primary test is the INTERACTION, "N vs W: up vs down" -- whether the NREM
#     change differs between the two REM groups. This is the claim the panel makes
#     (87% of REM-down units are also NREM-down against 39% of REM-up units). It carries
#     the same shared-Wake caveat, which is why the legend should name the test and not
#     an effect size.
#
# STARS ARE NOT DRAWN ON THE FIGURE. JS's standing rule is no inferential annotation on
# any panel. figS29_snr_rem_direction.py reads this CSV, prints the contrast it relies on,
# and draws nothing. The CSV is the record; the figure is the picture.
# ─────────────────────────────────────────────────────────────────────────────
#
# Reads:  <r_stats>/snr_rem_direction.csv   (code/preprocessing/stage_snr_rem_direction.py)
# Writes: <r_stats>/pvalues_figS28_snr_rem_direction.csv
#
# Run:  DISCO_ARTIFACT=masked DISCO_COHORT=published \
#           Rscript code/analysis/16_snr_rem_direction_lmm.R
# Needs: lme4, lmerTest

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
INFILE <- file.path(R_STATS_DIR, "snr_rem_direction.csv")
if (!file.exists(INFILE))
  stop(sprintf("Not found: %s\n  Run code/preprocessing/stage_snr_rem_direction.py first.",
               INFILE))

FR_FLOOR <- 0.01     # same floor as 4_spont_fr_lmm.R, applied before log2

d <- read.csv(INFILE, stringsAsFactors = FALSE)
# The stager already applied DISCO_COHORT. Re-applying here is a no-op that catches a
# stale CSV staged under a different cohort than this run asks for.
.n0 <- nrow(d); d <- d[.dc$in_cohort(d$session), ]
cat(sprintf("[cohort] %s  snr_rem_direction: %d -> %d rows\n", .dc$COHORT, .n0, nrow(d)))

d$log2_fr    <- log2(pmax(d$firing_rate, FR_FLOOR))
d$state      <- factor(d$state,   levels = c("W", "N", "R"))
d$rem_dir    <- factor(d$rem_dir, levels = c("down", "up"))     # down = reference
d$subject    <- factor(d$subject)
d$neuron_uid <- factor(d$neuron_uid)

n_units <- tapply(d$neuron_uid[d$state == "W"], d$rem_dir[d$state == "W"],
                  function(x) length(unique(x)))
cat(sprintf("units: REM-down %d | REM-up %d | animals %d | insertions %d\n",
            n_units[["down"]], n_units[["up"]],
            nlevels(d$subject), length(unique(d$session))))

ctrl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))

fit_tiered <- function(dd) {
  m2 <- tryCatch(suppressMessages(suppressWarnings(
    lmer(log2_fr ~ state * rem_dir + (state | subject) + (1 | neuron_uid),
         dd, control = ctrl))), error = function(e) NULL)
  if (!is.null(m2) && !lme4::isSingular(m2, tol = 1e-4))
    return(list(model = m2, re_struct = "state|subject + 1|neuron"))
  m1 <- tryCatch(suppressMessages(suppressWarnings(
    lmer(log2_fr ~ state * rem_dir + (1 | subject) + (1 | neuron_uid),
         dd, control = ctrl))), error = function(e) NULL)
  if (!is.null(m1) && !lme4::isSingular(m1, tol = 1e-4))
    return(list(model = m1, re_struct = "1|subject + 1|neuron"))
  m0 <- tryCatch(suppressMessages(suppressWarnings(
    lmer(log2_fr ~ state * rem_dir + (1 | neuron_uid), dd, control = ctrl))),
    error = function(e) NULL)
  if (!is.null(m0)) return(list(model = m0, re_struct = "1|neuron (subject dropped)"))
  NULL
}

ft <- fit_tiered(d)
if (is.null(ft)) stop("no random structure converged")
m <- ft$model
cat(sprintf("re_struct: %s\n", ft$re_struct))

test_contrast <- function(m, spec) {
  cf <- names(lme4::fixef(m))
  L  <- setNames(numeric(length(cf)), cf)
  miss <- setdiff(names(spec), cf)
  if (length(miss)) stop("coefficient(s) absent from model: ", paste(miss, collapse = ", "))
  L[names(spec)] <- spec
  ct <- lmerTest::contest1D(m, L, ddf = "Satterthwaite")
  list(est = ct[["Estimate"]], se = ct[["Std. Error"]],
       df = ct[["df"]], t = ct[["t value"]], p = ct[["Pr(>|t|)"]])
}

# PRE-SPECIFIED FAMILY. `selection` decides what enters the FDR correction:
#   clean              -> in the family
#   shared_wake_term   -> in the family, biased toward the reported direction
#   circular           -> reported, NOT in the family, stars forced NA
CONTRASTS <- list(
  list(label = "N vs W | REM-down",  spec = c(stateN = 1),
       selection = "shared_wake_term"),
  list(label = "N vs W | REM-up",    spec = c(stateN = 1, `stateN:rem_dirup` = 1),
       selection = "shared_wake_term"),
  list(label = "N vs W: up vs down", spec = c(`stateN:rem_dirup` = 1),
       selection = "shared_wake_term"),
  list(label = "R vs W | REM-down",  spec = c(stateR = 1),
       selection = "circular"),
  list(label = "R vs W | REM-up",    spec = c(stateR = 1, `stateR:rem_dirup` = 1),
       selection = "circular"),
  list(label = "R vs W: up vs down", spec = c(`stateR:rem_dirup` = 1),
       selection = "circular"),
  list(label = "Wake: up vs down",   spec = c(rem_dirup = 1),
       selection = "circular")
)

med <- function(sub, st) median(sub$firing_rate[sub$state == st], na.rm = TRUE)

rows <- lapply(CONTRASTS, function(cc) {
  r <- test_contrast(m, cc$spec)
  data.frame(
    figure = "S28", region = "SNr", contrast = cc$label, selection = cc$selection,
    log2_fold = round(r$est, 3), se = round(r$se, 3), t = round(r$t, 2),
    df = round(r$df, 1), p_raw = r$p,
    n_rem_down = n_units[["down"]], n_rem_up = n_units[["up"]],
    n_subjects = nlevels(d$subject), n_insertions = length(unique(d$session)),
    re_struct = ft$re_struct, cohort = .dc$COHORT, artifact = .dp$ARTIFACT,
    stringsAsFactors = FALSE)
})
res <- do.call(rbind, rows); rownames(res) <- NULL

# BH over the pre-specified family only; circular rows get no q and no stars.
in_family <- res$selection != "circular"
res$q_fdr <- NA_real_
res$q_fdr[in_family] <- p.adjust(res$p_raw[in_family], method = "BH")
res$stars <- NA_character_
res$stars[in_family] <- ifelse(res$q_fdr[in_family] < .001, "***",
                        ifelse(res$q_fdr[in_family] < .01,  "**",
                        ifelse(res$q_fdr[in_family] < .05,  "*", "n.s.")))

# Descriptive medians alongside, so the CSV is self-contained.
w <- d[d$state == "W", c("neuron_uid", "rem_dir", "nrem_dir")]
for (g in c("down", "up")) {
  sub <- d[d$rem_dir == g, ]
  res[[paste0("med_W_", g)]] <- round(med(sub, "W"), 2)
  res[[paste0("med_N_", g)]] <- round(med(sub, "N"), 2)
  res[[paste0("med_R_", g)]] <- round(med(sub, "R"), 2)
  wg <- w[w$rem_dir == g, ]
  res[[paste0("frac_nrem_down_", g)]] <- round(mean(wg$nrem_dir == "down"), 3)
}

out <- file.path(R_STATS_DIR, "pvalues_figS28_snr_rem_direction.csv")
dir.create(R_STATS_DIR, recursive = TRUE, showWarnings = FALSE)
write.csv(res, out, row.names = FALSE)

cat("\n")
print(res[, c("contrast", "selection", "log2_fold", "se", "df", "p_raw", "q_fdr", "stars")],
      row.names = FALSE)
cat(sprintf("\nPRIMARY (interaction): %s\n",
            with(res[res$contrast == "N vs W: up vs down", ],
                 sprintf("log2 fold %.3f (SE %.3f), t(%.1f)=%.2f, q=%.3g %s",
                         log2_fold, se, df, t, q_fdr, stars))))
cat("circular rows (R vs W, Wake) are selection-determined: no q, no stars, do not quote\n")
cat(sprintf("saved: %s\n", out))
