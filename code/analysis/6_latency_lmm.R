#!/usr/bin/env Rscript
# 6_latency_lmm.R — Table S7 stats. Reads cells_latency.csv, writes contrasts CSV.

suppressPackageStartupMessages({ library(dplyr); library(lme4); library(lmerTest); library(emmeans); library(here) })

# Same half-applied cohort shim as 1_arousal_glmm.R: disco_cohort(REPO_ROOT) was added
# without REPO_ROOT ever being defined, so this died with "object 'REPO_ROOT' not found"
# under every artifact. Defined once and reused, so the two calls cannot drift.
REPO_ROOT <- here::here()
source(file.path(REPO_ROOT, "code", "config.R")); .dp <- disco_paths(REPO_ROOT)  # variant-aware paths
.dc <- disco_cohort(REPO_ROOT)
IN_CSV  <- file.path(.dp$R_STATS, "latency_cortex", "cells_latency.csv")
OUT_CSV <- file.path(.dp$R_STATS, "latency_cortex", "latency_contrasts.csv")

STATES <- c("W","N","R")
# The cohort filter was previously spliced INTO this %>% pipeline, between read.csv and
# mutate, which left `nrow(cells)` running before `cells` existed and an orphaned mutate
# below it. The script therefore died with "object 'cells' not found" every time it ran.
# Read and shape first, THEN filter.
cells <- read.csv(IN_CSV, stringsAsFactors = FALSE) %>%
  mutate(logmed = log(cell_med), state = factor(state, levels = STATES))  # W = reference

# Cohort: READ-TIME filter (DISCO_COHORT; see disco_cohort in config.R).
.n0 <- nrow(cells); cells <- cells[.dc$in_cohort_sub(cells$subject), ]
cat(sprintf("[cohort] %s  latency: %d -> %d rows\n", .dc$COHORT, .n0, nrow(cells)))

RE_LADDER <- list(
  "subject+region+sep" = "(1|subject) + (1|region_group) + (1|sep)",
  "subject+region"     = "(1|subject) + (1|region_group)",
  "subject+sep"        = "(1|subject) + (1|sep)",
  "subject"            = "(1|subject)"
)

fit_ladder <- function(dat) {
  fallback <- NULL; fb_name <- NA
  for (nm in names(RE_LADDER)) {
    f <- as.formula(paste("logmed ~ state +", RE_LADDER[[nm]]))
    cand <- tryCatch(
      lmer(f, data = dat, REML = TRUE,
           control = lmerControl(check.conv.singular = .makeCC("ignore", tol = 1e-4))),
      error = function(e) NULL)
    if (is.null(cand)) next
    if (is.null(fallback)) { fallback <- cand; fb_name <- nm }
    if (!isSingular(cand, tol = 1e-4)) return(list(fit = cand, re = nm))
  }
  if (!is.null(fallback)) return(list(fit = fallback, re = paste0(fb_name, "*")))
  NULL
}

rows <- list()
for (meas in unique(cells$measure)) {
  for (stim in unique(cells$stimulus)) {
    s <- cells %>% filter(measure == meas, stimulus == stim)
    if (dplyr::n_distinct(s$state) < 3 || sum(s$state == "R") < 5) next

    res <- fit_ladder(s); if (is.null(res)) next
    fit <- res$fit

    n_mice  <- dplyr::n_distinct(s$subject)
    n_units <- sum(s$n)

    emm <- emmeans(fit, ~ state)                       # grid order = W, N, R
    con <- contrast(emm, method = list("N - W" = c(-1, 1, 0),
                                       "R - W" = c(-1, 0, 1),
                                       "R - N" = c( 0,-1, 1)),
                    adjust = "fdr")
    # INTERVALS AND TESTS ARE TAKEN SEPARATELY. summary(con, infer = c(TRUE, TRUE))
    # applies `adjust` to the interval as well as the test, and emmeans has no FDR
    # interval -- it silently substitutes BONFERRONI. With 3 contrasts that is
    # 0.05/3 = 0.0167, i.e. a 98.33% interval printed under a "95% CI" header, on all
    # 18 rows of table S7. One row showed it: Peak/Puff R - W printed 1.11
    # (0.98-1.26) beside P = 0.040 *, an interval spanning 1 next to a significant
    # test. Its true 95% Wald interval is 1.005-1.232 and excludes 1.
    # Unadjusted 95% intervals with BH-adjusted P values is the usual convention and
    # is internally consistent here: BH p >= raw p, so any row significant after FDR
    # is significant unadjusted and its 95% interval must clear the null.
    ci <- as.data.frame(confint(con, adjust = "none", level = 0.95))
    cs <- as.data.frame(summary(con, infer = c(FALSE, TRUE)))
    stopifnot(identical(as.character(cs$contrast), as.character(ci$contrast)))
    cs$lower.CL <- ci$lower.CL
    cs$upper.CL <- ci$upper.CL

    first  <- c("N - W"="N","R - W"="R","R - N"="R")
    second <- c("N - W"="W","R - W"="W","R - N"="N")
    pm <- s %>% distinct(state, pooled_med); pm <- setNames(pm$pooled_med, pm$state)

    for (i in seq_len(nrow(cs))) {
      lab <- as.character(cs$contrast[i]); a <- first[[lab]]; b <- second[[lab]]
      rows[[length(rows)+1]] <- data.frame(
        Measure=meas, Stimulus=tools::toTitleCase(stim), Contrast=lab,
        n_mice=n_mice, n_units=n_units, n_cells=nrow(s), re_struct=res$re,
        med_first=unname(pm[a]), med_second=unname(pm[b]),
        delta_ms=unname(pm[a]-pm[b]), exp_beta=exp(cs$estimate[i]),
        ci_lo=exp(cs$lower.CL[i]), ci_hi=exp(cs$upper.CL[i]),
        beta=cs$estimate[i], p_fdr=cs$p.value[i], stringsAsFactors=FALSE)
    }
  }
}
out <- bind_rows(rows)
bad <- out %>% filter(abs(delta_ms) > 1, abs(beta) > 0.02, sign(delta_ms) != sign(beta))
cat(if (nrow(bad)==0) "SIGN CHECK: PASS\n" else "SIGN CHECK: FAIL\n"); if (nrow(bad)>0) print(bad)
write.csv(out, OUT_CSV, row.names = FALSE)
cat("wrote", OUT_CSV, "\n")
print(out[, c("Measure","Stimulus","Contrast","n_mice","n_units","re_struct","exp_beta","p_fdr")], row.names = FALSE)