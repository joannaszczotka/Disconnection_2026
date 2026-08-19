# Variant-aware path resolution for the Disconnection pipeline (R mirror of config.py).
#
# Selected by the DISCO_VARIANT env var (default "main" = published behaviour):
#   main / arousal / day1 / day2
#
# disco_paths(repo_root) returns a list of variant-aware dirs. Each R script already
# computes its own REPO_ROOT, so it just does:
#     source(file.path(REPO_ROOT, "code", "config.R")); .dp <- disco_paths(REPO_ROOT)
# and uses .dp$R_STATS / .dp$PROCESSED instead of file.path(REPO_ROOT, "data", ...).
# No package dependencies (no 'here'), so it runs under any R.
#
# For "main" these equal the original locations -> main output unchanged by construction.
# psth_cache is always the SHARED copy (all states incl. arousal + both days already
# present) -> never duplicated per variant.

disco_paths <- function(repo_root) {
  variant <- Sys.getenv("DISCO_VARIANT", "main")
  stopifnot(variant %in% c("main", "arousal", "day1", "day2"))
  shared <- file.path(repo_root, "data", "processed")
  if (variant == "main") {
    list(VARIANT = variant,
         PROCESSED = shared,
         R_STATS   = file.path(repo_root, "data", "r_stats"),
         PSTH_CACHE = file.path(shared, "psth_cache"),
         SHARED_PROCESSED = shared)
  } else {
    v <- file.path(repo_root, "data", "variants", variant)
    list(VARIANT = variant,
         PROCESSED = file.path(v, "processed"),
         R_STATS   = file.path(v, "r_stats"),
         PSTH_CACHE = file.path(shared, "psth_cache"),
         SHARED_PROCESSED = shared)
  }
}
