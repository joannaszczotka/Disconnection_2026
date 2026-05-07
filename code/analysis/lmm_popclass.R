# run_popclass_lmm.R
#
# Linear mixed-effects models for population-class fractions (Fig 4 component).
#
# For each metric (persister, newcomer, early_only, ongoer) and each threshold
# (bs1sd primary, p95 robustness), fits:
#
#   value_mean ~ state + (1|subject) + (1|session) + (1|sep) + (1|region)
#
# with a singular-fit fallback that drops random effects in order
# (sep -> session) until the model is non-singular.
#
# Pairwise W/N/R contrasts via emmeans (Holm-adjusted within model).
# Also fits a state x stimulus interaction and reports simple effects per stimulus.
#
# Inputs:  data/r_stats/popclass/popclass_data.csv
# Outputs: data/r_stats/popclass/
#            popclass_lmm_contrasts.csv
#            popclass_lmm_emmeans.csv
#            popclass_anova_<metric>.csv
#            Table_popclass_contrasts.csv
#
# Usage from repo root:
#   Rscript code/analysis/run_popclass_lmm.R

suppressPackageStartupMessages({
  library(lme4)
  library(lmerTest)
  library(emmeans)
  library(dplyr)
})

# ── Paths: auto-detect repo root from script location ──────────────────────
script_path <- tryCatch(
  normalizePath(sub("--file=", "", commandArgs(trailingOnly = FALSE)[
    grep("--file=", commandArgs(trailingOnly = FALSE))
  ])),
  error = function(e) NA
)
if (is.na(script_path) || length(script_path) == 0) {
  REPO_ROOT <- normalizePath(".")
} else {
  REPO_ROOT <- normalizePath(file.path(dirname(script_path), "..", ".."))
}

INPUT_DIR  <- file.path(REPO_ROOT, "data", "r_stats", "popclass")
OUTPUT_DIR <- INPUT_DIR
dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)

INPUT_PATH <- file.path(INPUT_DIR, "popclass_data.csv")

# ── Constants ──────────────────────────────────────────────────────────────
METRICS <- c("persister", "newcomer", "early_only", "ongoer")
THRESHOLDS <- c("bs1sd", "p95")
RE <- "(1 | subject) + (1 | session) + (1 | sep) + (1 | region)"
MIN_ROWS <- 30

# ── Helpers ────────────────────────────────────────────────────────────────
fmt_p <- function(p) {
  ifelse(p < 0.001, "< 0.001", sprintf("%.3f", p))
}

fmt_star <- function(p) {
  ifelse(p < 0.001, "***",
    ifelse(p < 0.01, "**",
      ifelse(p < 0.05, "*", "n.s.")))
}

fit_lmm_with_fallback <- function(formula_str, data, label = "") {
  f <- as.formula(formula_str)
  m <- lmer(f, data = data)

  if (isSingular(m)) {
    cat(sprintf("  [%s] singular, dropping (1|sep)\n", label))
    f2 <- as.formula(gsub(" \\+ \\(1 \\| sep\\)", "", formula_str))
    m <- lmer(f2, data = data)

    if (isSingular(m)) {
      cat(sprintf("  [%s] still singular, dropping (1|session)\n", label))
      f3 <- as.formula(gsub(" \\+ \\(1 \\| session\\) \\+ \\(1 \\| sep\\)",
                            "", formula_str))
      m <- lmer(f3, data = data)
    }
  }
  m
}

# ── Main ───────────────────────────────────────────────────────────────────
cat(sprintf("Repo root:  %s\n", REPO_ROOT))
cat(sprintf("Input:      %s\n", INPUT_PATH))
cat(sprintf("Output dir: %s\n", OUTPUT_DIR))

if (!file.exists(INPUT_PATH)) {
  stop(sprintf("Input not found: %s", INPUT_PATH))
}

d <- read.csv(INPUT_PATH, stringsAsFactors = FALSE)
cat(sprintf("\nLoaded: %d rows\n", nrow(d)))

# Factor coding
d$subject  <- factor(d$subject)
d$session  <- factor(d$session)
d$sep      <- factor(d$sep)
d$state    <- factor(d$state, levels = c("W", "N", "R"))
d$stimulus <- factor(d$stimulus)
d$region   <- factor(d$region)

cat(sprintf("  Subjects: %d, Sessions: %d, Probes: %d, Regions: %d\n",
            length(unique(d$subject)), length(unique(d$session)),
            length(unique(d$sep)), length(unique(d$region))))

all_contrasts <- list()
all_emmeans   <- list()

# ── Loop over thresholds and metrics ──
for (thr in THRESHOLDS) {
  cat(sprintf("\n%s\nThreshold: %s\n%s\n",
              strrep("=", 60), thr, strrep("=", 60)))

  for (met in METRICS) {
    metric_name <- paste0(met, "_", thr)
    cat(sprintf("\n%s\n%s\n", strrep("-", 50), metric_name))

    dsub <- d %>% filter(metric == metric_name, is.finite(value_mean))
    if (nrow(dsub) < MIN_ROWS) {
      cat(sprintf("  Skipped: only %d rows\n", nrow(dsub)))
      next
    }
    cat(sprintf("  N = %d rows\n", nrow(dsub)))

    # Primary model: state-only
    model_label <- if (thr == "bs1sd") {
      paste0("popclass_", met)
    } else {
      paste0("popclass_", met, "_", thr)
    }

    m <- fit_lmm_with_fallback(
      paste("value_mean ~ state +", RE),
      dsub, model_label
    )
    cat("  Fixed effects:\n")
    print(summary(m)$coefficients)

    em <- emmeans(m, pairwise ~ state, adjust = "holm")

    cdf <- as.data.frame(summary(em$contrasts))
    cdf$model <- model_label
    cdf$metric <- met
    cdf$threshold <- thr
    cdf$star <- fmt_star(cdf$p.value)
    all_contrasts[[length(all_contrasts) + 1]] <- cdf

    edf <- as.data.frame(summary(em$emmeans))
    edf$model <- model_label
    edf$metric <- met
    edf$threshold <- thr
    all_emmeans[[length(all_emmeans) + 1]] <- edf

    # State x stimulus interaction (primary threshold only)
    if (thr == "bs1sd") {
      cat("\n  state x stimulus interaction:\n")
      m_stim <- fit_lmm_with_fallback(
        paste("value_mean ~ state * stimulus +", RE),
        dsub, paste0(model_label, "_stim")
      )
      a <- anova(m_stim, type = 3)
      print(a)

      em_stim <- emmeans(m_stim, pairwise ~ state | stimulus, adjust = "holm")
      cdf_stim <- as.data.frame(summary(em_stim$contrasts))
      cdf_stim$model <- paste0(model_label, "_by_stim")
      cdf_stim$metric <- met
      cdf_stim$threshold <- thr
      cdf_stim$star <- fmt_star(cdf_stim$p.value)
      all_contrasts[[length(all_contrasts) + 1]] <- cdf_stim

      adf <- as.data.frame(a)
      adf$Term <- rownames(adf)
      adf$model <- paste0(model_label, "_anova")
      adf$metric <- met
      write.csv(adf,
                file.path(OUTPUT_DIR, sprintf("popclass_anova_%s.csv", met)),
                row.names = FALSE)
    }
  }
}

# ── Export ─────────────────────────────────────────────────────────────────
cat(sprintf("\n%s\nEXPORT\n%s\n", strrep("=", 60), strrep("=", 60)))

contrasts_df <- do.call(rbind, all_contrasts)
contrasts_path <- file.path(OUTPUT_DIR, "popclass_lmm_contrasts.csv")
write.csv(contrasts_df, contrasts_path, row.names = FALSE)
cat(sprintf("Contrasts: %s (%d rows)\n", contrasts_path, nrow(contrasts_df)))

emmeans_df <- do.call(rbind, all_emmeans)
emmeans_path <- file.path(OUTPUT_DIR, "popclass_lmm_emmeans.csv")
write.csv(emmeans_df, emmeans_path, row.names = FALSE)
cat(sprintf("EMMs:      %s\n", emmeans_path))

# Manuscript-style summary table (CSV only)
tbl_rows <- list()
for (met in METRICS) {
  ml <- paste0("popclass_", met)
  csub <- contrasts_df %>% filter(model == ml)
  for (i in seq_len(nrow(csub))) {
    r <- csub[i, ]
    tbl_rows[[length(tbl_rows) + 1]] <- data.frame(
      Metric     = met,
      Threshold  = r$threshold,
      Comparison = r$contrast,
      Estimate   = round(r$estimate, 4),
      SE         = round(r$SE, 4),
      df         = round(r$df, 1),
      t          = round(r$t.ratio, 3),
      p          = fmt_p(r$p.value),
      Sig        = r$star,
      stringsAsFactors = FALSE
    )
  }
}
tbl <- do.call(rbind, tbl_rows)
tbl_path <- file.path(OUTPUT_DIR, "Table_popclass_contrasts.csv")
write.csv(tbl, tbl_path, row.names = FALSE)
cat(sprintf("Table:     %s\n", tbl_path))

cat("\nDone.\n")