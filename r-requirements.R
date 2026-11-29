# R dependencies for code/analysis.
#
# Pinned to the versions the submitted model fits were produced with. lme4 and emmeans in
# particular are version-sensitive: a different optimiser default or degrees-of-freedom
# method can change the reported contrasts, so the pins are part of the record.
#
#     Rscript r-requirements.R
#
# Tested on R 4.3.3 (Ubuntu 24.04).

PKGS <- c(
  lme4        = "2.0.1",    # every mixed model
  lmerTest    = "3.2.1",    # Satterthwaite denominator df
  emmeans     = "2.0.3",    # estimated marginal means and contrasts
  dplyr       = "1.2.0",
  tidyr       = "1.3.2",
  here        = "1.0.2",    # repository-root-relative paths
  arrow       = "24.0.0",   # reads the parquet inputs
  car         = "3.1.5",    # type-III Anova
  blme        = "1.0.7",    # weakly-informative priors on singular fits
  performance = "0.16.0"    # model diagnostics
)

if (!requireNamespace("remotes", quietly = TRUE)) {
  install.packages("remotes", repos = "https://cloud.r-project.org")
}

for (p in names(PKGS)) {
  want <- PKGS[[p]]
  have <- tryCatch(as.character(packageVersion(p)), error = function(e) NA_character_)
  if (identical(have, want)) {
    message(sprintf("%-12s %s  ok", p, want))
  } else {
    message(sprintf("%-12s installing %s (found: %s)", p, want, ifelse(is.na(have), "none", have)))
    remotes::install_version(p, version = want, repos = "https://cloud.r-project.org",
                             upgrade = "never")
  }
}
