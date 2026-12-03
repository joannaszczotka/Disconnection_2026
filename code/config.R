# Variant- and artifact-aware path resolution for the Disconnection pipeline
# (R mirror of config.py).
#
# Two independent env vars:
#   DISCO_VARIANT   main / arousal / day1 / day2 / off0600   (default "main")
#   DISCO_ARTIFACT  raw / masked                             (default "masked")
#
# disco_paths(repo_root) returns a list of resolved dirs. Each R script already computes
# its own REPO_ROOT, so it just does:
#     source(file.path(REPO_ROOT, "code", "config.R")); .dp <- disco_paths(REPO_ROOT)
# and uses .dp$R_STATS / .dp$PROCESSED instead of file.path(REPO_ROOT, "data", ...).
# No package dependencies (no 'here'), so it runs under any R.
#
# For main + raw these equal the original locations -> published output unchanged by
# construction.
#
# VARIANT does NOT split PROCESSED / PSTH_CACHE: a variant is a read-time trial filter
# over one superset, so sharing is correct. ARTIFACT DOES split them: it changes the
# underlying data (the stimulus-offset transient is masked out of the per-probe PSTHs),
# so the derived products genuinely differ and must not collide. Keep this in step with
# config.py, which applies the same rule.

# ── Cohort (R mirror of cohort.py / config.select_cohort) ──────────────────
#
# DISCO_COHORT  extended / published / standard   (default "extended")
#   extended   all 31 animals -- the revision cohort
#   published  the frozen 24 the paper was submitted on, INCLUDING dropping the
#              added sessions of published animals (Lucius/Ernie day1)
#   standard   the 28 that ran the standard stimulus design: extended minus the
#              three FAST_ISI animals. Use for anything stimulus-evoked.
#
# The subject lists are NOT retyped here. They are read from code/cohort_manifest.csv,
# which `python code/cohort.py` regenerates from cohort.py -- the single source of
# truth. Retyping them in R is exactly the drift that once left three different
# SUBJECTS lists in the tree.
#
#     .dc <- disco_cohort(REPO_ROOT)
#     df  <- df[.dc$in_cohort(df$subject_expt_probe), ]
#
disco_cohort <- function(repo_root) {
  cohort <- Sys.getenv("DISCO_COHORT", "extended")
  stopifnot(cohort %in% c("extended", "published", "standard"))

  man_path <- file.path(repo_root, "code", "cohort_manifest.csv")
  if (!file.exists(man_path)) {
    stop("Missing ", man_path, " -- regenerate with: python code/cohort.py")
  }
  man <- read.csv(man_path, stringsAsFactors = FALSE)
  man$added_sessions[is.na(man$added_sessions)] <- ""

  published <- man$subject[man$provenance == "published"]
  added     <- man$subject[man$provenance == "added"]
  excluded  <- man$subject[man$provenance == "excluded"]
  fast_isi  <- man$subject[man$fast_isi == 1]

  subjects <- switch(cohort,
    published = published,
    standard  = setdiff(c(published, added), fast_isi),
    extended  = c(published, added))

  # (subject, experiment) pairs that are ADDED sessions of published animals; these
  # are outside `published` even though the animal is inside it.
  added_pairs <- do.call(rbind, lapply(seq_len(nrow(man)), function(i) {
    if (!nzchar(man$added_sessions[i])) return(NULL)
    data.frame(subject = man$subject[i],
               experiment = strsplit(man$added_sessions[i], ";")[[1]],
               stringsAsFactors = FALSE)
  }))

  in_cohort <- function(keys) {
    parts <- strsplit(as.character(keys), "_", fixed = TRUE)
    subj  <- vapply(parts, function(p) p[1], character(1))
    expt  <- vapply(parts, function(p) if (length(p) > 1) p[2] else NA_character_,
                    character(1))
    keep <- subj %in% subjects & !(subj %in% excluded)
    if (cohort == "published" && !is.null(added_pairs)) {
      is_added <- paste(subj, expt) %in% paste(added_pairs$subject,
                                               added_pairs$experiment)
      keep <- keep & !is_added
    }
    keep
  }

  # Most staged CSVs carry `subject` (+ `experiment`/`session`) rather than a probe
  # key, and in_cohort() cannot read those -- it splits on "_" and needs three parts.
  # `experiment` matters only for DISCO_COHORT=published, which must also drop the
  # ADDED sessions of published animals (Lucius/Ernie day1).
  in_cohort_sub <- function(subject, experiment = NULL) {
    subject <- as.character(subject)
    if (is.null(experiment)) {
      return(in_cohort(paste0(subject, "_x_x")))
    }
    in_cohort(paste0(subject, "_", as.character(experiment), "_x"))
  }

  list(COHORT = cohort, SUBJECTS = subjects, FAST_ISI = fast_isi,
       in_cohort = in_cohort, in_cohort_sub = in_cohort_sub)
}

disco_paths <- function(repo_root) {
  variant  <- Sys.getenv("DISCO_VARIANT",  "main")
  artifact <- Sys.getenv("DISCO_ARTIFACT", "masked")   # see config.py for why
  stopifnot(variant  %in% c("main", "arousal", "day1", "day2", "off0600"))
  stopifnot(artifact %in% c("raw", "masked"))

  shared <- file.path(repo_root, "data", "processed")   # trial-invariant files live here
  rstats <- file.path(repo_root, "data", "r_stats")

  processed <- shared
  rstats_v  <- if (variant == "main") rstats else file.path(rstats, variant)

  if (artifact != "raw") {
    sub       <- paste0("artifact_", artifact)
    processed <- file.path(shared, sub)
    rstats_v  <- file.path(rstats_v, sub)
  }

  # Figure/table output dirs, mirroring config.py lines 80-85 and 109-110: bare under
  # main+raw, then VARIANT, then artifact. config.R did not expose these at all, so an R
  # script needing a table path had to hardcode one -- 1_arousal_glmm.R used
  # here::here("tables", ...) and therefore wrote MASKED results over the PUBLISHED raw
  # table on 2026-09-26. Any R script writing a figure or table must use .dp$TAB_DIR /
  # .dp$FIG_DIR, never here::here.
  figdir <- if (variant == "main") file.path(repo_root, "figures")
            else file.path(repo_root, "figures", variant)
  tabdir <- if (variant == "main") file.path(repo_root, "tables")
            else file.path(repo_root, "tables", variant)
  if (artifact != "raw") {
    figdir <- file.path(figdir, paste0("artifact_", artifact))
    tabdir <- file.path(tabdir, paste0("artifact_", artifact))
  }

  list(VARIANT   = variant,
       FIG_DIR   = figdir,
       TAB_DIR   = tabdir,
       ARTIFACT  = artifact,
       PROCESSED = processed,
       R_STATS   = rstats_v,
       PSTH_CACHE = file.path(processed, "psth_cache"),
       SHARED_PROCESSED = shared)   # artifact-invariant files (fsi_clusters, evoked LFP)
}
