# ============================================================
# Table S1 — stimulus-evoked arousal rate: binomial GLMM (replaces the GEE).
#
# Random-slope version. A random intercept alone makes within-animal contrasts
# anti-conservative (it absorbs each animal's baseline but not between-animal
# variation in the effects), so with many trials the within-state stimulus
# contrasts blow up to implausible z/p for n = 25 animals. Fix: a by-animal
# random slope for the factor each contrast varies over (Barr et al. 2013).
#
# Each contrast family is read from the model carrying its matching slope:
#   Panel A (NREM vs REM | stimulus):   arousal ~ state*stimulus + (1+state|animal)
#   Panel B (stimulus pairs | state):   arousal ~ state*stimulus + (1+stimulus|animal)
#   Pooled  (NREM vs REM, "All"):       arousal ~ state          + (1+state|animal)
# A convergence ladder steps each down (correlated -> uncorrelated -> blme
# covariance prior -> intercept-only with a WARNING) and prints which structure
# was actually used. 
#
# Multiplicity: emmeans contrasts are extracted with adjust = "none" so the only
# correction is the Benjamini-Hochberg FDR applied below (otherwise emmeans would
# silently Tukey-adjust the pairwise sets). BH is applied within hypothesis family:
# the state contrasts across the three stimulus modalities (panel A, 3 tests) and
# the stimulus contrasts (panel B, 6 tests), each corrected separately. The pooled
# "All" state contrast is the union of the three single-stimulus tests, so it is
# not independent of them and is reported without additional correction (a family
# of one); see the `fdr_family` column.
#
# Reads:  data/processed/df_trials.parquet  (animal, session, state{N,IS,R},
#                                            arousal{Y,N}, stimulus)
# Writes: tables/table_s1_arousal_glmm.csv  (panel, comparison, within, OR,
#                                            ci_low, ci_high, z, pval, pval_bh)
# ============================================================
suppressMessages({ library(arrow); library(lme4); library(emmeans); library(blme); library(here) })
# one-time, if needed:  install.packages("blme", repos="https://cloud.r-project.org")

# ---- load + recode ----------------------------------------------------------
# REPO_ROOT was referenced by disco_cohort() below but never defined, so this script
# failed with "object 'REPO_ROOT' not found" under EVERY artifact -- which is why it had
# no masked output at all. Defined once here and used for both calls, so the two cannot
# drift apart again.
REPO_ROOT <- here::here()
source(file.path(REPO_ROOT, "code", "config.R")); .dp <- disco_paths(REPO_ROOT)  # variant-aware paths
.dc <- disco_cohort(REPO_ROOT)
df <- read_parquet(file.path(.dp$PROCESSED, "df_trials.parquet"))
# Cohort: READ-TIME filter (DISCO_COHORT; see disco_cohort in config.R).
.n0 <- nrow(df); df <- df[.dc$in_cohort_sub(df$animal, df$session), ]
cat(sprintf("[cohort] %s  df_trials: %d -> %d rows\n", .dc$COHORT, .n0, nrow(df)))
STIMULI <- c("flash", "click", "puff")    # excludes movie / USV, per Methods
df <- subset(df, state %in% c("N", "R") & stimulus %in% STIMULI)
d <- data.frame(
  arousal  = as.integer(df$arousal == "Y"),
  state    = factor(df$state,    levels = c("N", "R")),    # N = NREM, R = REM
  stimulus = factor(df$stimulus, levels = STIMULI),
  animal   = factor(df$animal),
  session  = factor(df$session)
)
cat("cells (state x stimulus):\n"); print(addmargins(table(d$state, d$stimulus)))
cat("\narousal rate by cell:\n")
print(round(tapply(d$arousal, list(d$state, d$stimulus), mean), 3))

ctrl <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))

# ---- convergence ladder -----------------------------------------------------
fit_one <- function(f, data, ctrl)
  tryCatch(suppressWarnings(glmer(f, data, binomial, control = ctrl)),
           error = function(e) NULL)

fit_ladder <- function(fixed, re_specs, data, ctrl, label) {
  for (re in re_specs) {
    m  <- fit_one(as.formula(paste(fixed, "+", re)), data, ctrl)
    ok <- !is.null(m) && is.null(m@optinfo$conv$lme4$messages) && !isSingular(m)
    cat(sprintf("  [%-6s] %-26s -> %s\n", label, re,
        if (is.null(m)) "error"
        else if (ok) "OK"
        else paste0(ifelse(is.null(m@optinfo$conv$lme4$messages), "", "nonconv "),
                    ifelse(isSingular(m), "singular", ""))))
    if (ok) { attr(m, "re") <- re; return(m) }
  }
  # Nothing clean. Regularize the richest spec with a weak prior on the
  # RANDOM-EFFECTS covariance (cov.prior = wishart) -- this is the term that
  # went singular. fixef.prior is a mild N(0, sd=3) guard against logistic
  # separation only; it does NOT fix the random effects.
  re <- re_specs[1]
  p  <- length(fixef(fit_one(as.formula(paste(fixed, "+ (1|animal)")), data, ctrl)))
  m  <- tryCatch(suppressWarnings(bglmer(
          as.formula(paste(fixed, "+", re)), data, binomial,
          cov.prior   = wishart(),
          fixef.prior = normal(cov = diag(9, p)),
          control     = ctrl)),
        error = function(e) NULL)
  if (!is.null(m)) {
    cat(sprintf("  [%-6s] -> blme cov prior on %s\n", label, re))
    attr(m, "re") <- paste(re, "+ blme cov prior"); return(m)
  }
  warning(sprintf("[%s] no random-slope model converged; using (1|animal). ",
                  label), "Contrasts may be anti-conservative -- consider GEE.")
  m <- fit_one(as.formula(paste(fixed, "+ (1|animal)")), data, ctrl)
  attr(m, "re") <- "(1 | animal)  [WARNING: intercept-only]"
  m
}

cat("\nfitting (ladder: correlated slope -> uncorrelated -> cov prior -> intercept):\n")
fixed_full <- "arousal ~ state * stimulus"
m_A <- fit_ladder(fixed_full, c("(1 + state | animal)",    "(1 + state || animal)"),    d, ctrl, "PanelA")
m_B <- fit_ladder(fixed_full, c("(1 + stimulus | animal)", "(1 + stimulus || animal)"), d, ctrl, "PanelB")
m_P <- fit_ladder("arousal ~ state", c("(1 + state | animal)", "(1 + state || animal)"), d, ctrl, "Pooled")

cat("\nrandom-effects structure used (report this in Methods/footnote):\n")
cat("  Panel A  (state | stimulus):   ", attr(m_A, "re"), "\n")
cat("  Panel B  (stimulus | state):   ", attr(m_B, "re"), "\n")
cat("  Pooled   (state, 'All'):       ", attr(m_P, "re"), "\n")

# ---- the 10 contrasts -------------------------------------------------------
# adjust = "none" everywhere: the single BH-FDR below is the only correction.

# Panel A: NREM vs REM within each stimulus
sA <- summary(contrast(emmeans(m_A, ~ state | stimulus), "pairwise", adjust = "none"),
              infer = c(TRUE, TRUE))
A1 <- data.frame(
  panel = "A", comparison = "NREM vs. REM",
  within = c(flash = "Flash", click = "Click", puff = "Puff")[as.character(sA$stimulus)],
  OR = exp(sA$estimate), ci_low = exp(sA$asymp.LCL), ci_high = exp(sA$asymp.UCL),
  z = sA$z.ratio, pval = sA$p.value, stringsAsFactors = FALSE)

# pooled "All"
sP <- summary(contrast(emmeans(m_P, ~ state), "pairwise", adjust = "none"),
              infer = c(TRUE, TRUE))
A2 <- data.frame(
  panel = "A", comparison = "NREM vs. REM", within = "All",
  OR = exp(sP$estimate), ci_low = exp(sP$asymp.LCL), ci_high = exp(sP$asymp.UCL),
  z = sP$z.ratio, pval = sP$p.value, stringsAsFactors = FALSE)

# Panel B: stimulus pairs within each state
sB <- summary(contrast(emmeans(m_B, ~ stimulus | state),
                       method = list("Click vs. Flash" = c(-1, 1, 0),
                                     "Puff vs. Flash"  = c(-1, 0, 1),
                                     "Puff vs. Click"  = c( 0, -1, 1)),
                       adjust = "none"),
              infer = c(TRUE, TRUE))
B <- data.frame(
  panel = "B", comparison = as.character(sB$contrast),
  within = c(N = "NREM", R = "REM")[as.character(sB$state)],
  OR = exp(sB$estimate), ci_low = exp(sB$asymp.LCL), ci_high = exp(sB$asymp.UCL),
  z = sB$z.ratio, pval = sB$p.value, stringsAsFactors = FALSE)

# ---- assemble + BH-FDR within hypothesis family ----------------------------
tab <- rbind(A1, A2, B)

# Family definition. "All" pools flash/click/puff, so it is NOT independent of
# the three single-stimulus state contrasts; it is split out and reported
# without further correction (a family of one). The two panels are distinct
# hypothesis families and are corrected separately.
tab$fdr_family <- with(tab,
  ifelse(panel == "A" & within == "All", "pooled_all",
  ifelse(panel == "A",                   "stateA_by_stim",
                                         "stimB_by_state")))
tab$pval_bh <- ave(tab$pval, tab$fdr_family,
                   FUN = function(p) p.adjust(p, method = "BH"))

# --- Alternative (single conservative family over the 9 non-redundant tests),
# --- if you prefer one correction to two separate panels:
# tab$fdr_family <- ifelse(tab$panel == "A" & tab$within == "All",
#                          "pooled_all", "main9")
# tab$pval_bh <- ave(tab$pval, tab$fdr_family, FUN = function(p) p.adjust(p, "BH"))

# .dp$TAB_DIR, not here::here("tables"): the hardcoded form ignored DISCO_ARTIFACT and
# wrote masked results over the published raw table.
out <- file.path(.dp$TAB_DIR, "table_s1_arousal_glmm.csv")
dir.create(dirname(out), showWarnings = FALSE, recursive = TRUE)
write.csv(tab, out, row.names = FALSE)
cat("\nwrote:", out, "\n\n")
print(tab, digits = 3, row.names = FALSE)