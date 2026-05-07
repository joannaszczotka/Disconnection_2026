# =============================================================================
# Cosine retention — mixed-effects models (matches original numerically)
# =============================================================================
#
# Nesting: mouse (subject) -> session (subject:experiment) -> sep (probe)
#   subject_expt_probe = "ANPIX33-Arvid_discoflow1_imec0"
#     subject    = ANPIX33-Arvid
#     experiment = discoflow1
#     probe      = imec0
#
# Random effects: (1|subject) + (1|session) + (1|sep) + (1|region)
#
# Models:
#   1a. peak_cos ~ State (within-state)
#   1b. peak_cos ~ State (wake template)         <- main
#   2.  tau_ms   ~ State (within-state)
#   3a/b. AUC ~ State (within / wake template)
#   4.  value_z  ~ State * Metric                <- DOUBLE DISSOCIATION
#   5a/b/c. State * Stimulus interactions
#   6.  Region random slopes (BLUPs)
#   m6_per_region. Per-cortical-region pairwise contrasts (Panel F, always runs)
#
# Outputs (data/r_stats/cosine/):
#   PRIMARY:
#     lmm_contrasts.csv, lmm_emmeans.csv, region_blups.csv (if convergent),
#     cortex_robustness_wilcoxon.csv,
#     cosine_anova_double_dissociation.csv (m4 ANOVA, for table renderer)
#   SUPPLEMENTARY ANALYTICAL:
#     Table_S1_fixed_effects.csv, Table_S1_pairwise_contrasts.csv,
#     Table_S2_estimated_marginal_means.csv, Table_S3_ANOVA.csv,
#     Table_S4a/b_double_dissociation_*.csv, Table_S5_by_stimulus_contrasts.csv,
#     Table_S6_random_effects.csv, Table_S7_model_overview.csv
# =============================================================================

suppressPackageStartupMessages({
  library(lme4)
  library(lmerTest)
  library(emmeans)
  library(performance)
  library(dplyr)
  library(tidyr)
})

# ──────────── PATHS ────────────
args <- commandArgs(trailingOnly = FALSE)
script_arg <- grep("^--file=", args, value = TRUE)
if (length(script_arg) > 0) {
  script_path <- normalizePath(sub("^--file=", "", script_arg[1]))
  REPO_ROOT <- dirname(dirname(dirname(script_path)))
} else {
  REPO_ROOT <- normalizePath(file.path(dirname(sys.frame(1)$ofile), "..", ".."))
}
BASE <- file.path(REPO_ROOT, "data", "r_stats", "cosine")
dir.create(BASE, showWarnings = FALSE, recursive = TRUE)

cat("BASE:", BASE, "\n\n")

d <- read.csv(file.path(BASE, "cosine_summary.csv"), stringsAsFactors = FALSE)

# ──────────── NESTING STRUCTURE ────────────
d$subject  <- as.factor(d$subject)
d$session  <- as.factor(paste(d$subject, d$experiment, sep = ":"))
d$sep      <- as.factor(d$subject_expt_probe)
d$state    <- factor(d$state, levels = c("W", "N", "R"))
d$stimulus <- as.factor(d$stimulus)
d$region   <- as.factor(d$region)

cat("Loaded:", nrow(d), "rows\n")
cat("  Subjects:", length(unique(d$subject)), "\n")
cat("  Sessions:", length(unique(d$session)), "\n")
cat("  Probes (sep):", length(unique(d$sep)), "\n")
cat("  Regions:", length(unique(d$region)), "\n")
cat("  Stimuli:", paste(levels(d$stimulus), collapse = ", "), "\n")
cat("  Analysis types:", paste(unique(d$analysis_type), collapse = ", "), "\n")

# Cortex set (used only for m6_per_region — Panel F)
CORTEX <- c("VISp", "VISpm", "VISa", "VISam", "SSp", "SSs",
            "MOp", "MOs", "AUD", "ACA", "RSP")

# Split
d_ws <- d %>% filter(analysis_type == "within_state")
d_wt <- d %>% filter(analysis_type == "wake_template")

# ──────────── FIT HELPER (matches original) ────────────
fit_lmm <- function(formula_str, data, label = "") {
  f <- as.formula(formula_str)
  m <- lmer(f, data = data)
  if (isSingular(m)) {
    cat("  [", label, "] singular, dropping probe level\n")
    f2 <- as.formula(gsub(" \\+ \\(1 \\| sep\\)", "", formula_str))
    m <- lmer(f2, data = data)
    if (isSingular(m)) {
      cat("  [", label, "] still singular, dropping session level\n")
      f3 <- as.formula(gsub(" \\+ \\(1 \\| session\\) \\+ \\(1 \\| sep\\)",
                            "", formula_str))
      m <- lmer(f3, data = data)
    }
  }
  cat("  [", label, "] RE levels:",
      paste(names(VarCorr(m)), collapse = " / "), "\n")
  return(m)
}

# ──────────── CSV OUTPUT HELPERS ────────────
all_contrasts <- list()
all_emmeans   <- list()

save_contrasts <- function(em_obj, model_name) {
  cdf <- as.data.frame(summary(em_obj$contrasts))
  cdf$model <- model_name
  cdf$star <- ifelse(cdf$p.value < 0.001, "***",
              ifelse(cdf$p.value < 0.01, "**",
              ifelse(cdf$p.value < 0.05, "*", "n.s.")))
  all_contrasts[[length(all_contrasts) + 1]] <<- cdf
}

save_emmeans <- function(em_obj, model_name) {
  edf <- as.data.frame(summary(em_obj$emmeans))
  edf$model <- model_name
  all_emmeans[[length(all_emmeans) + 1]] <<- edf
}

RE <- "(1 | subject) + (1 | session) + (1 | sep) + (1 | region)"


# ══════════════════════════════════════════════════════════════
# MODEL 1a: Peak cosine ~ State (within-state template)
# ══════════════════════════════════════════════════════════════
cat("\n", strrep("=", 60), "\n")
cat("MODEL 1a: Peak cosine ~ State (within-state template)\n")
cat(strrep("=", 60), "\n")

m1a <- fit_lmm(paste("peak_cos ~ state +", RE), d_ws, "m1a")

cat("\nFixed effects:\n")
print(summary(m1a)$coefficients)

em1a <- emmeans(m1a, pairwise ~ state, adjust = "holm")
cat("\nPairwise contrasts (Holm):\n")
print(em1a$contrasts)
cat("\nEMMs:\n")
print(em1a$emmeans)

save_contrasts(em1a, "m1a_peak_cos_within_state")
save_emmeans(em1a, "m1a_peak_cos_within_state")


# ══════════════════════════════════════════════════════════════
# MODEL 1b: Peak cosine ~ State (wake template) *** MAIN ***
# ══════════════════════════════════════════════════════════════
cat("\n", strrep("=", 60), "\n")
cat("MODEL 1b: Peak cosine ~ State (wake template) *** MAIN ***\n")
cat(strrep("=", 60), "\n")

m1b <- fit_lmm(paste("peak_cos ~ state +", RE), d_wt, "m1b")

cat("\nFixed effects:\n")
print(summary(m1b)$coefficients)

em1b <- emmeans(m1b, pairwise ~ state, adjust = "holm")
cat("\nPairwise contrasts (Holm):\n")
print(em1b$contrasts)
cat("\nEMMs:\n")
print(em1b$emmeans)

save_contrasts(em1b, "m1b_peak_cos_wake_template")
save_emmeans(em1b, "m1b_peak_cos_wake_template")


# ══════════════════════════════════════════════════════════════
# MODEL 2: Tau ~ State (within-state)
# ══════════════════════════════════════════════════════════════
cat("\n", strrep("=", 60), "\n")
cat("MODEL 2: Half-life (tau) ~ State (within-state)\n")
cat(strrep("=", 60), "\n")

d_ws_tau <- d_ws %>% filter(is.finite(tau_ms))
cat("Valid tau rows:", nrow(d_ws_tau), "/", nrow(d_ws), "\n")

m2 <- fit_lmm(paste("tau_ms ~ state +", RE), d_ws_tau, "m2")

cat("\nFixed effects:\n")
print(summary(m2)$coefficients)

em2 <- emmeans(m2, pairwise ~ state, adjust = "holm")
cat("\nPairwise contrasts:\n")
print(em2$contrasts)
cat("\nEMMs:\n")
print(em2$emmeans)

save_contrasts(em2, "m2_tau_within_state")
save_emmeans(em2, "m2_tau_within_state")


# ══════════════════════════════════════════════════════════════
# MODEL 3: AUC ~ State
# ══════════════════════════════════════════════════════════════
cat("\n", strrep("=", 60), "\n")
cat("MODEL 3a: AUC ~ State (within-state)\n")
cat(strrep("=", 60), "\n")

m3a <- fit_lmm(paste("auc ~ state +", RE), d_ws %>% filter(is.finite(auc)), "m3a")
cat("\nFixed effects:\n")
print(summary(m3a)$coefficients)
em3a <- emmeans(m3a, pairwise ~ state, adjust = "holm")
print(em3a$contrasts)
save_contrasts(em3a, "m3a_auc_within_state")
save_emmeans(em3a, "m3a_auc_within_state")

cat("\n", strrep("=", 60), "\n")
cat("MODEL 3b: AUC ~ State (wake template)\n")
cat(strrep("=", 60), "\n")

m3b <- fit_lmm(paste("auc ~ state +", RE), d_wt %>% filter(is.finite(auc)), "m3b")
cat("\nFixed effects:\n")
print(summary(m3b)$coefficients)
em3b <- emmeans(m3b, pairwise ~ state, adjust = "holm")
print(em3b$contrasts)
save_contrasts(em3b, "m3b_auc_wake_template")
save_emmeans(em3b, "m3b_auc_wake_template")


# ══════════════════════════════════════════════════════════════
# MODEL 4: State x Metric — DOUBLE DISSOCIATION
# ══════════════════════════════════════════════════════════════
cat("\n", strrep("=", 60), "\n")
cat("MODEL 4: State x Metric (tau vs wake peak) — DOUBLE DISSOCIATION\n")
cat(strrep("=", 60), "\n")

d_tau <- d_ws %>%
  filter(is.finite(tau_ms)) %>%
  select(subject, session, sep, region, stimulus, state, tau_ms) %>%
  mutate(metric = "tau_within", value = tau_ms)

d_pk <- d_wt %>%
  filter(is.finite(peak_cos)) %>%
  select(subject, session, sep, region, stimulus, state, peak_cos) %>%
  mutate(metric = "peakcos_wake", value = peak_cos)

d_dd <- bind_rows(
  d_tau %>% select(subject, session, sep, region, stimulus, state, metric, value),
  d_pk  %>% select(subject, session, sep, region, stimulus, state, metric, value)
) %>%
  group_by(metric) %>%
  mutate(value_z = scale(value)[, 1]) %>%
  ungroup()

d_dd$metric <- factor(d_dd$metric, levels = c("tau_within", "peakcos_wake"))
d_dd$state  <- factor(d_dd$state, levels = c("W", "N", "R"))

cat("  tau_within:", sum(d_dd$metric == "tau_within"), "rows\n")
cat("  peakcos_wake:", sum(d_dd$metric == "peakcos_wake"), "rows\n")

m4 <- fit_lmm(paste("value_z ~ state * metric +", RE), d_dd, "m4")

cat("\nANOVA (Type III):\n")
a4 <- anova(m4, type = 3)
print(a4)

cat("\nFixed effects:\n")
print(summary(m4)$coefficients)

em4 <- emmeans(m4, pairwise ~ state | metric, adjust = "holm")
cat("\nSimple effects of State within each metric:\n")
print(em4$contrasts)
cat("\nEMMs:\n")
print(em4$emmeans)

cat("\nInteraction contrasts (N-R gap differs across metrics?):\n")
ic4 <- contrast(em4$emmeans, interaction = "pairwise")
print(ic4)

save_contrasts(em4, "m4_double_dissociation")

# Save interaction contrasts separately
ic4_df <- as.data.frame(summary(ic4))
ic4_df$model <- "m4_interaction_contrasts"
ic4_df$star <- ifelse(ic4_df$p.value < 0.001, "***",
              ifelse(ic4_df$p.value < 0.01, "**",
              ifelse(ic4_df$p.value < 0.05, "*", "n.s.")))
all_contrasts[[length(all_contrasts) + 1]] <- ic4_df

# Also save m4 ANOVA for table renderer convenience
a4_df <- as.data.frame(a4)
a4_df$Term <- rownames(a4_df)
a4_df$model <- "m4_double_dissociation"
write.csv(a4_df, file.path(BASE, "cosine_anova_double_dissociation.csv"),
          row.names = FALSE)
cat("Wrote cosine_anova_double_dissociation.csv\n")

cat("\nInterpretation:\n")
cat("  Significant state:metric -> mechanisms dissociable\n")
cat("  N-R differs across metrics -> tau(N~R) but peak_cos(N>R)\n")
cat("  = REM occlusion is NOT the same as NREM fragmentation\n")


# ══════════════════════════════════════════════════════════════
# MODEL 5: State x Stimulus
# ══════════════════════════════════════════════════════════════
cat("\n", strrep("=", 60), "\n")
cat("MODEL 5a: State x Stimulus on peak_cos (within-state)\n")
cat(strrep("=", 60), "\n")

m5a <- fit_lmm(paste("peak_cos ~ state * stimulus +", RE), d_ws, "m5a")
cat("\nANOVA:\n")
print(anova(m5a, type = 3))
em5a <- emmeans(m5a, pairwise ~ state | stimulus, adjust = "holm")
cat("\nSimple effects:\n")
print(em5a$contrasts)
save_contrasts(em5a, "m5a_peak_cos_within_by_stim")


cat("\n", strrep("=", 60), "\n")
cat("MODEL 5b: State x Stimulus on peak_cos (wake template)\n")
cat(strrep("=", 60), "\n")

m5b <- fit_lmm(paste("peak_cos ~ state * stimulus +", RE), d_wt, "m5b")
cat("\nANOVA:\n")
print(anova(m5b, type = 3))
em5b <- emmeans(m5b, pairwise ~ state | stimulus, adjust = "holm")
cat("\nSimple effects:\n")
print(em5b$contrasts)
cat("\nEMMs:\n")
print(em5b$emmeans)
save_contrasts(em5b, "m5b_peak_cos_wake_by_stim")
save_emmeans(em5b, "m5b_peak_cos_wake_by_stim")


cat("\n", strrep("=", 60), "\n")
cat("MODEL 5c: State x Stimulus on tau (within-state)\n")
cat(strrep("=", 60), "\n")

m5c <- fit_lmm(paste("tau_ms ~ state * stimulus +", RE),
               d_ws %>% filter(is.finite(tau_ms)), "m5c")
cat("\nANOVA:\n")
print(anova(m5c, type = 3))
em5c <- emmeans(m5c, pairwise ~ state | stimulus, adjust = "holm")
cat("\nSimple effects:\n")
print(em5c$contrasts)
save_contrasts(em5c, "m5c_tau_within_by_stim")


# ══════════════════════════════════════════════════════════════
# MODEL 6: Region random slopes (BLUPs only — informational)
# ══════════════════════════════════════════════════════════════
cat("\n", strrep("=", 60), "\n")
cat("MODEL 6: Region random slopes — BLUPs\n")
cat(strrep("=", 60), "\n")

tryCatch({
  m6 <- lmer(peak_cos ~ state + (1 | subject) + (1 | session) + (1 | sep) +
               (state | region),
             data = d_wt,
             control = lmerControl(optimizer = "bobyqa",
                                   optCtrl = list(maxfun = 1e5)))

  cat("\nFixed effects:\n")
  print(summary(m6)$coefficients)

  re6 <- ranef(m6)$region
  re6$region <- rownames(re6)
  re6 <- re6[order(re6$stateR), ]
  cat("\nRegion BLUPs (sorted by REM slope):\n")
  print(re6)

  write.csv(re6, file.path(BASE, "region_blups.csv"), row.names = FALSE)
  cat("  -> Saved region_blups.csv\n")

  cat("\n  Negative stateR = disconnects MORE in REM\n")
  cat("  Positive stateR = RESISTS REM disconnection\n")
}, error = function(e) {
  cat("\nRandom slopes failed:", e$message, "\n")
  cat("(Per-cortical-region pairwise contrasts run separately below.)\n")
})


# ══════════════════════════════════════════════════════════════
# m6_per_region: Per-cortical-region pairwise state contrasts (Panel F)
# Always runs (cortex only) — uses default optimizer to match original.
# ══════════════════════════════════════════════════════════════
cat("\n", strrep("=", 60), "\n")
cat("m6_per_region: Per-cortical-region pairwise state contrasts (Panel F)\n")
cat(strrep("=", 60), "\n")

for (reg in CORTEX) {
  dsub <- d_wt %>% filter(region == reg)
  if (nrow(dsub) < 20 || length(unique(dsub$state)) < 3) {
    cat(sprintf("  %-6s  skipped (n=%d, states=%d)\n",
                reg, nrow(dsub), length(unique(dsub$state))))
    next
  }
  tryCatch({
    msub <- lmer(peak_cos ~ state + (1 | subject), data = dsub)
    emsub <- emmeans(msub, pairwise ~ state, adjust = "holm")
    cdf <- as.data.frame(summary(emsub$contrasts))
    cdf$region <- reg
    cdf$model <- "m6_per_region"
    cdf$star <- ifelse(cdf$p.value < 0.001, "***",
                ifelse(cdf$p.value < 0.01, "**",
                ifelse(cdf$p.value < 0.05, "*", "n.s.")))
    all_contrasts[[length(all_contrasts) + 1]] <- cdf

    wn <- cdf %>% filter(contrast == "W - N")
    wr <- cdf %>% filter(contrast == "W - R")
    cat(sprintf("  %-6s  W-N: d=%+.3f p=%.3g %s | W-R: d=%+.3f p=%.3g %s\n",
                reg,
                wn$estimate, wn$p.value, wn$star,
                wr$estimate, wr$p.value, wr$star))
  }, error = function(e2) {
    cat(sprintf("  %-6s  failed: %s\n", reg, e2$message))
  })
}


# ══════════════════════════════════════════════════════════════
# DIAGNOSTICS
# ══════════════════════════════════════════════════════════════
cat("\n", strrep("=", 60), "\n")
cat("DIAGNOSTICS\n")
cat(strrep("=", 60), "\n")

cat("\nNesting: subject -> session (subject:experiment) -> sep (subject_expt_probe)\n")
cat("Crossed: region\n")

for (mod_name in c("m1a", "m1b", "m2", "m4")) {
  m <- get(mod_name)
  cat(sprintf("\n%s: singular=%s", mod_name, isSingular(m)))
  tryCatch({
    r2 <- performance::r2(m)
    cat(sprintf("  R2m=%.4f  R2c=%.4f",
        as.numeric(r2$R2_marginal), as.numeric(r2$R2_conditional)))
  }, error = function(e) cat("  R2 failed"))
  cat("\n")
}


# ══════════════════════════════════════════════════════════════
# EXPORT CSVs
# ══════════════════════════════════════════════════════════════
cat("\n", strrep("=", 60), "\n")
cat("EXPORTING CSVs\n")
cat(strrep("=", 60), "\n")

# Harmonize columns across heterogeneous contrast tables (m4 interaction has
# state_pairwise/metric_pairwise; by-stim has stimulus; per-region has region)
contrast_cols <- unique(unlist(lapply(all_contrasts, names)))
all_contrasts_aligned <- lapply(all_contrasts, function(df) {
  for (col in contrast_cols) {
    if (!col %in% names(df)) df[[col]] <- NA
  }
  df[, contrast_cols]
})
contrasts_df <- do.call(rbind, all_contrasts_aligned)
contrasts_path <- file.path(BASE, "lmm_contrasts.csv")
write.csv(contrasts_df, contrasts_path, row.names = FALSE)
cat("\nContrasts:", contrasts_path, "\n")
cat("  ", nrow(contrasts_df), "rows from",
    length(unique(contrasts_df$model)), "models\n")
cat("  Models:", paste(unique(contrasts_df$model), collapse = ", "), "\n")

emm_cols <- unique(unlist(lapply(all_emmeans, names)))
all_emmeans_aligned <- lapply(all_emmeans, function(df) {
  for (col in emm_cols) {
    if (!col %in% names(df)) df[[col]] <- NA
  }
  df[, emm_cols]
})
emmeans_df <- do.call(rbind, all_emmeans_aligned)
emmeans_path <- file.path(BASE, "lmm_emmeans.csv")
write.csv(emmeans_df, emmeans_path, row.names = FALSE)
cat("\nEMMs:", emmeans_path, "\n")
cat("  ", nrow(emmeans_df), "rows\n")

cat("\n\n== DONE ==\n")
cat("Manuscript stats:\n")
cat("  Model 1b: wake template peak_cos ~ State (W > N > R)\n")
cat("  Model 2:  within-state tau ~ State (W >> N ~ R)\n")
cat("  Model 4:  State x Metric = DOUBLE DISSOCIATION\n")
cat("  Model 5:  State x Stimulus breakdown\n")
cat("  m6_per_region: Per-cortical-region pairwise contrasts (Panel F)\n")


# ══════════════════════════════════════════════════════════════
# MANUSCRIPT TABLES (Supplementary)
# ══════════════════════════════════════════════════════════════
cat("\n", strrep("=", 60), "\n")
cat("GENERATING MANUSCRIPT TABLES\n")
cat(strrep("=", 60), "\n")

fmt_p <- function(p) {
  ifelse(p < 0.001, "< 0.001",
  ifelse(p < 0.01, sprintf("%.3f", p),
  sprintf("%.3f", p)))
}

fmt_star <- function(p) {
  ifelse(p < 0.001, "***",
  ifelse(p < 0.01, "**",
  ifelse(p < 0.05, "*", "")))
}

extract_fixed <- function(model, model_label, dv_label) {
  s <- summary(model)
  cf <- as.data.frame(s$coefficients)
  cf$Term <- rownames(cf); cf$Model <- model_label; cf$DV <- dv_label
  names(cf)[names(cf) == "Std. Error"] <- "SE"
  names(cf)[names(cf) == "t value"]    <- "t"
  names(cf)[names(cf) == "Pr(>|t|)"]   <- "p_raw"
  cf$p   <- fmt_p(cf$p_raw)
  cf$Sig <- fmt_star(cf$p_raw)
  cf <- cf[, c("Model", "DV", "Term", "Estimate", "SE", "df", "t", "p", "Sig")]
  cf$Estimate <- round(cf$Estimate, 4)
  cf$SE       <- round(cf$SE, 4)
  cf$df       <- round(cf$df, 1)
  cf$t        <- round(cf$t, 3)
  rownames(cf) <- NULL
  cf
}

extract_contrasts <- function(em_obj, model_label, dv_label,
                              extra_col = NULL, extra_val = NULL) {
  cdf <- as.data.frame(summary(em_obj$contrasts))
  cdf$Model <- model_label; cdf$DV <- dv_label
  if (!is.null(extra_col)) cdf[[extra_col]] <- extra_val
  cdf$p   <- fmt_p(cdf$p.value)
  cdf$Sig <- fmt_star(cdf$p.value)
  names(cdf)[names(cdf) == "contrast"] <- "Comparison"
  names(cdf)[names(cdf) == "estimate"] <- "Estimate"
  cdf$Estimate <- round(cdf$Estimate, 4)
  cdf$SE       <- round(cdf$SE, 4)
  cdf$df       <- round(cdf$df, 1)
  cdf$t.ratio  <- round(cdf$t.ratio, 3)
  names(cdf)[names(cdf) == "t.ratio"] <- "t"
  keep <- c("Model", "DV")
  if (!is.null(extra_col)) keep <- c(keep, extra_col)
  keep <- c(keep, "Comparison", "Estimate", "SE", "df", "t", "p", "Sig")
  cdf <- cdf[, keep]
  rownames(cdf) <- NULL
  cdf
}

extract_emmeans_tbl <- function(em_obj, model_label, dv_label) {
  edf <- as.data.frame(summary(em_obj$emmeans))
  edf$Model <- model_label; edf$DV <- dv_label
  names(edf)[names(edf) == "state"]  <- "State"
  names(edf)[names(edf) == "emmean"] <- "EMM"
  edf$EMM      <- round(edf$EMM, 4)
  edf$SE       <- round(edf$SE, 4)
  edf$df       <- round(edf$df, 1)
  edf$lower.CL <- round(edf$lower.CL, 4)
  edf$upper.CL <- round(edf$upper.CL, 4)
  names(edf)[names(edf) == "lower.CL"] <- "CI_lower"
  names(edf)[names(edf) == "upper.CL"] <- "CI_upper"
  edf <- edf[, c("Model", "DV", "State", "EMM", "SE", "df",
                 "CI_lower", "CI_upper")]
  rownames(edf) <- NULL
  edf
}

extract_anova <- function(model, model_label, dv_label) {
  a <- anova(model, type = 3)
  adf <- as.data.frame(a)
  adf$Term <- rownames(adf); adf$Model <- model_label; adf$DV <- dv_label
  names(adf)[names(adf) == "Sum Sq"]  <- "SS"
  names(adf)[names(adf) == "Mean Sq"] <- "MS"
  names(adf)[names(adf) == "NumDF"]   <- "df_num"
  names(adf)[names(adf) == "DenDF"]   <- "df_den"
  names(adf)[names(adf) == "F value"] <- "F"
  names(adf)[names(adf) == "Pr(>F)"]  <- "p_raw"
  adf$p   <- fmt_p(adf$p_raw)
  adf$Sig <- fmt_star(adf$p_raw)
  adf$SS     <- round(adf$SS, 3)
  adf$MS     <- round(adf$MS, 3)
  adf$df_den <- round(adf$df_den, 1)
  adf$F      <- round(adf$F, 3)
  adf <- adf[, c("Model", "DV", "Term", "SS", "MS", "df_num", "df_den",
                 "F", "p", "Sig")]
  rownames(adf) <- NULL
  adf
}

extract_re <- function(model, model_label) {
  vc <- as.data.frame(VarCorr(model))
  vc$Model <- model_label
  vc <- vc[, c("Model", "grp", "var1", "vcov", "sdcor")]
  names(vc) <- c("Model", "Group", "Term", "Variance", "SD")
  vc$Variance <- round(vc$Variance, 6)
  vc$SD       <- round(vc$SD, 4)
  vc$Term[is.na(vc$Term)] <- "(Intercept)"
  rownames(vc) <- NULL
  vc
}

# Table_S1
tbl_fixed <- rbind(
  extract_fixed(m1b, "1b", "Peak cosine (wake template)"),
  extract_fixed(m2,  "2",  "Time to half-peak (within-state)"),
  extract_fixed(m4,  "4",  "State x Metric (z-scored)")
)
tbl_contrasts <- rbind(
  extract_contrasts(em1b, "1b", "Peak cosine (wake template)"),
  extract_contrasts(em2,  "2",  "Time to half-peak (within-state)"),
  extract_contrasts(em3a, "3a", "AUC (within-state)"),
  extract_contrasts(em3b, "3b", "AUC (wake template)")
)
write.csv(tbl_fixed, file.path(BASE, "Table_S1_fixed_effects.csv"), row.names = FALSE)
write.csv(tbl_contrasts, file.path(BASE, "Table_S1_pairwise_contrasts.csv"), row.names = FALSE)
cat("\n  Table_S1_fixed_effects.csv\n  Table_S1_pairwise_contrasts.csv\n")

# Table_S2
tbl_emm <- rbind(
  extract_emmeans_tbl(em1b, "1b", "Peak cosine (wake template)"),
  extract_emmeans_tbl(em2,  "2",  "Time to half-peak (within-state)"),
  extract_emmeans_tbl(em1a, "1a", "Peak cosine (within-state)")
)
write.csv(tbl_emm, file.path(BASE, "Table_S2_estimated_marginal_means.csv"),
          row.names = FALSE)
cat("  Table_S2_estimated_marginal_means.csv\n")

# Table_S3
tbl_anova <- rbind(
  extract_anova(m4,  "4 (Double dissociation)", "State x Metric (z-scored)"),
  extract_anova(m5a, "5a", "Peak cosine (within-state) ~ State x Stimulus"),
  extract_anova(m5b, "5b", "Peak cosine (wake template) ~ State x Stimulus"),
  extract_anova(m5c, "5c", "Time to half-peak ~ State x Stimulus")
)
write.csv(tbl_anova, file.path(BASE, "Table_S3_ANOVA.csv"), row.names = FALSE)
cat("  Table_S3_ANOVA.csv\n")

# Table_S4a/b
tbl_dd_simple <- extract_contrasts(em4, "4", "State x Metric (z-scored)")
ic4_summary <- as.data.frame(summary(ic4))
ic4_summary$Model <- "4 (interaction)"
ic4_summary$DV    <- "Metric difference in State contrast"
ic4_summary$p     <- fmt_p(ic4_summary$p.value)
ic4_summary$Sig   <- fmt_star(ic4_summary$p.value)
ic4_summary$estimate <- round(ic4_summary$estimate, 4)
ic4_summary$SE       <- round(ic4_summary$SE, 4)
ic4_summary$df       <- round(ic4_summary$df, 1)
ic4_summary$t.ratio  <- round(ic4_summary$t.ratio, 3)
write.csv(tbl_dd_simple,
          file.path(BASE, "Table_S4a_double_dissociation_simple_effects.csv"),
          row.names = FALSE)
write.csv(ic4_summary,
          file.path(BASE, "Table_S4b_double_dissociation_interaction_contrasts.csv"),
          row.names = FALSE)
cat("  Table_S4a_double_dissociation_simple_effects.csv\n")
cat("  Table_S4b_double_dissociation_interaction_contrasts.csv\n")

# Table_S5
tbl_stim_rows <- list()
for (stim_name in levels(d$stimulus)) {
  sub_wt <- d_wt %>% filter(stimulus == stim_name)
  if (nrow(sub_wt) > 20) {
    tryCatch({
      m_tmp <- fit_lmm(paste("peak_cos ~ state +", RE), sub_wt,
                       paste("s5b", stim_name))
      em_tmp <- emmeans(m_tmp, pairwise ~ state, adjust = "holm")
      tbl_stim_rows[[length(tbl_stim_rows) + 1]] <-
        extract_contrasts(em_tmp, "5b", "Peak cosine (wake template)",
                          "Stimulus", stim_name)
    }, error = function(e) {})
  }
  sub_ws <- d_ws %>% filter(stimulus == stim_name, is.finite(tau_ms))
  if (nrow(sub_ws) > 20) {
    tryCatch({
      m_tmp <- fit_lmm(paste("tau_ms ~ state +", RE), sub_ws,
                       paste("s5c", stim_name))
      em_tmp <- emmeans(m_tmp, pairwise ~ state, adjust = "holm")
      tbl_stim_rows[[length(tbl_stim_rows) + 1]] <-
        extract_contrasts(em_tmp, "5c", "Time to half-peak (within-state)",
                          "Stimulus", stim_name)
    }, error = function(e) {})
  }
}
tbl_stim_final <- if (length(tbl_stim_rows) > 0)
  do.call(rbind, tbl_stim_rows) else data.frame()
write.csv(tbl_stim_final,
          file.path(BASE, "Table_S5_by_stimulus_contrasts.csv"),
          row.names = FALSE)
cat("  Table_S5_by_stimulus_contrasts.csv\n")

# Table_S6
tbl_re <- rbind(
  extract_re(m1b, "1b (peak cos, wake template)"),
  extract_re(m2,  "2 (time to half-peak)"),
  extract_re(m4,  "4 (double dissociation)")
)
write.csv(tbl_re, file.path(BASE, "Table_S6_random_effects.csv"), row.names = FALSE)
cat("  Table_S6_random_effects.csv\n")

# Table_S7
model_summary <- data.frame(
  Model = character(), DV = character(), Formula = character(),
  N_obs = integer(), N_subjects = integer(), N_regions = integer(),
  Singular = logical(), R2_marginal = numeric(), R2_conditional = numeric(),
  stringsAsFactors = FALSE
)
for (mod_info in list(
  list(m = m1a, label = "1a", dv = "Peak cosine (within-state)"),
  list(m = m1b, label = "1b", dv = "Peak cosine (wake template)"),
  list(m = m2,  label = "2",  dv = "Time to half-peak (within-state)"),
  list(m = m3a, label = "3a", dv = "AUC (within-state)"),
  list(m = m3b, label = "3b", dv = "AUC (wake template)"),
  list(m = m4,  label = "4",  dv = "State x Metric (z-scored)")
)) {
  m_data <- mod_info$m@frame
  r2m <- tryCatch(round(as.numeric(performance::r2(mod_info$m)$R2_marginal), 4),
                  error = function(e) NA)
  r2c <- tryCatch(round(as.numeric(performance::r2(mod_info$m)$R2_conditional), 4),
                  error = function(e) NA)
  model_summary <- rbind(model_summary, data.frame(
    Model = mod_info$label, DV = mod_info$dv,
    Formula = paste(deparse(formula(mod_info$m)), collapse = ""),
    N_obs = nrow(m_data),
    N_subjects = length(unique(m_data$subject)),
    N_regions = length(unique(m_data$region)),
    Singular = isSingular(mod_info$m),
    R2_marginal = r2m, R2_conditional = r2c,
    stringsAsFactors = FALSE
  ))
}
write.csv(model_summary, file.path(BASE, "Table_S7_model_overview.csv"),
          row.names = FALSE)
cat("  Table_S7_model_overview.csv\n")

cat("\n  All supplementary tables saved to:", BASE, "\n")


# ══════════════════════════════════════════════════════════════
# ROBUSTNESS: Subject-level paired Wilcoxon
# ══════════════════════════════════════════════════════════════
# Aggregate to one value per subject × state (averaging across all
# probes, regions, stimuli), then paired Wilcoxon.
# Note: original labels this "Pooled cortex" but does not filter to cortex —
# the data is averaged across all regions. Preserved verbatim to match values.

cat("\n", strrep("=", 60), "\n")
cat("ROBUSTNESS: Subject-level paired Wilcoxon (cortex)\n")
cat(strrep("=", 60), "\n")

fmt_star_w <- function(p) {
  ifelse(p < 0.001, "***",
  ifelse(p < 0.01, "**",
  ifelse(p < 0.05, "*", "n.s.")))
}

robust_rows <- list()

# ── Pooled cortex ──
cat("\n--- Pooled cortex ---\n")
for (metric_info in list(
  list(name = "tau_ms", atype = "within_state", label = "tau (within-state)",
       lmm_model = "m2_tau_within_state"),
  list(name = "peak_cos", atype = "wake_template", label = "peak_cos (wake tmpl)",
       lmm_model = "m1b_peak_cos_wake_template"),
  list(name = "auc", atype = "within_state", label = "AUC (within-state)",
       lmm_model = "m3a_auc_within_state"),
  list(name = "auc", atype = "wake_template", label = "AUC (wake tmpl)",
       lmm_model = "m3b_auc_wake_template")
)) {
  dsrc <- d %>%
    filter(analysis_type == metric_info$atype,
           is.finite(!!sym(metric_info$name))) %>%
    group_by(subject, state) %>%
    summarise(val = mean(!!sym(metric_info$name), na.rm = TRUE), .groups = "drop") %>%
    pivot_wider(names_from = state, values_from = val)

  cat("\n  ", metric_info$label, ":\n")

  for (pair in list(c("W","N"), c("W","R"), c("N","R"))) {
    s1 <- pair[1]; s2 <- pair[2]
    if (!(s1 %in% names(dsrc)) || !(s2 %in% names(dsrc))) {
      cat(sprintf("    %s-%s: missing data\n", s1, s2)); next
    }
    paired <- dsrc[complete.cases(dsrc[, c(s1, s2)]), ]
    n <- nrow(paired)
    if (n < 5) {
      cat(sprintf("    %s-%s: n=%d (too few)\n", s1, s2, n)); next
    }

    wt <- wilcox.test(paired[[s1]], paired[[s2]], paired = TRUE)
    delta <- mean(paired[[s1]] - paired[[s2]], na.rm = TRUE)
    star <- fmt_star_w(wt$p.value)

    lmm_sub <- contrasts_df[contrasts_df$model == metric_info$lmm_model, ]
    lmm_row <- lmm_sub[lmm_sub$contrast == paste(s1, "-", s2), ]
    lmm_star <- if (nrow(lmm_row) > 0) lmm_row$star[1] else "?"

    cat(sprintf("    %s-%s: n=%d, Δ=%+.2f, p=%.4f %s (LMM was %s)\n",
                s1, s2, n, delta, wt$p.value, star, lmm_star))

    robust_rows[[length(robust_rows) + 1]] <- data.frame(
      level = "pooled_cortex",
      metric = metric_info$label,
      contrast = paste(s1, "-", s2),
      n_subjects = n,
      delta = round(delta, 4),
      wilcox_p = wt$p.value,
      wilcox_star = star,
      lmm_star = lmm_star,
      stringsAsFactors = FALSE
    )
  }
}

# ── By stimulus ──
cat("\n--- By stimulus ---\n")
for (stim_name in levels(d$stimulus)) {
  cat("\n  Stimulus:", stim_name, "\n")
  for (metric_info in list(
    list(name = "tau_ms", atype = "within_state", label = "tau (within-state)",
         lmm_model = "m5c_tau_within_by_stim"),
    list(name = "peak_cos", atype = "wake_template", label = "peak_cos (wake tmpl)",
         lmm_model = "m5b_peak_cos_wake_by_stim")
  )) {
    dsrc <- d %>%
      filter(analysis_type == metric_info$atype,
             stimulus == stim_name,
             is.finite(!!sym(metric_info$name))) %>%
      group_by(subject, state) %>%
      summarise(val = mean(!!sym(metric_info$name), na.rm = TRUE), .groups = "drop") %>%
      pivot_wider(names_from = state, values_from = val)

    cat("    ", metric_info$label, ":\n")
    for (pair in list(c("W","N"), c("W","R"), c("N","R"))) {
      s1 <- pair[1]; s2 <- pair[2]
      if (!(s1 %in% names(dsrc)) || !(s2 %in% names(dsrc))) next
      paired <- dsrc[complete.cases(dsrc[, c(s1, s2)]), ]
      n <- nrow(paired)
      if (n < 5) {
        cat(sprintf("      %s-%s: n=%d (too few)\n", s1, s2, n)); next
      }

      wt <- wilcox.test(paired[[s1]], paired[[s2]], paired = TRUE)
      delta <- mean(paired[[s1]] - paired[[s2]], na.rm = TRUE)
      star <- fmt_star_w(wt$p.value)

      lmm_sub <- contrasts_df[contrasts_df$model == metric_info$lmm_model, ]
      if ("stimulus" %in% names(lmm_sub)) {
        lmm_sub <- lmm_sub[lmm_sub$stimulus == stim_name, ]
      }
      lmm_row <- lmm_sub[lmm_sub$contrast == paste(s1, "-", s2), ]
      lmm_star <- if (nrow(lmm_row) > 0) lmm_row$star[1] else "?"

      cat(sprintf("      %s-%s: n=%d, Δ=%+.2f, p=%.4f %s (LMM was %s)\n",
                  s1, s2, n, delta, wt$p.value, star, lmm_star))

      robust_rows[[length(robust_rows) + 1]] <- data.frame(
        level = paste0("stim_", stim_name),
        metric = metric_info$label,
        contrast = paste(s1, "-", s2),
        n_subjects = n,
        delta = round(delta, 4),
        wilcox_p = wt$p.value,
        wilcox_star = star,
        lmm_star = lmm_star,
        stringsAsFactors = FALSE
      )
    }
  }
}

if (length(robust_rows) > 0) {
  robust_df <- do.call(rbind, robust_rows)
  robust_path <- file.path(BASE, "cortex_robustness_wilcoxon.csv")
  write.csv(robust_df, robust_path, row.names = FALSE)
  cat("\n\nRobustness table:", robust_path, "\n")

  flipped <- robust_df[robust_df$lmm_star != "n.s." & robust_df$wilcox_star == "n.s.", ]
  if (nrow(flipped) > 0) {
    cat("\n⚠ LMM significant but Wilcoxon n.s. (potential inflation):\n")
    for (i in seq_len(nrow(flipped))) {
      r <- flipped[i, ]
      cat(sprintf("  %s | %s | %s: LMM %s → Wilcoxon n.s. (p=%.3f, n=%d)\n",
                  r$level, r$metric, r$contrast, r$lmm_star, r$wilcox_p, r$n_subjects))
    }
  } else {
    cat("\n✓ All LMM-significant results survive subject-level Wilcoxon.\n")
  }
}