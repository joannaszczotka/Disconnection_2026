#!/usr/bin/env python3
"""Fail if the repository has picked up a path that only resolves on one machine.

Three things make a checkout unrunnable for anyone else, and all three have bitten this
repo before, so they are checked rather than remembered:

  1. A home-directory literal (`/Users/...`, `/home/...`). Nobody else has that path, and
     it puts the author's account name in public source.
  2. A data-root literal with no environment override. The raw tree is not redistributed,
     so every reference to it must go through DISCOFLOW_DATA_ROOT (or one of the narrower
     DISCOFLOW_*/DISCO_* overrides) and be documented in the README.
  3. A test on the CHECKOUT'S DIRECTORY NAME. The GitHub repository is Disconnection_2026,
     so `git clone` produces a directory called Disconnection_2026; code that insists on
     the name "Disconnection" fails on a default clone. Find the root by looking for
     code/config.py instead.
  4. A path built ABOVE the repository root. `Path(REPO).parent`, or `parents[n]` with an n
     that climbs past the root, names a sibling directory that only exists next to this
     checkout. The literals in 1 are easy to see; these are computed, so a grep for the
     author's home directory does not find them. Inputs belong under config's roots.

Usage:  python code/qc/check_portability.py        (exit 1 on any finding)
        python code/qc/check_portability.py --list (print findings, exit 0)
"""
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXTS = {".py", ".R", ".r", ".sh", ".yaml", ".yml", ".toml", ".cfg", ".ini"}

HOME = re.compile(r"/(?:Users|home)/[A-Za-z0-9._@%+-]+/")
ROOT = re.compile(r"[\"'](/Volumes/|/mnt/|/data/)")
OVERRIDE = re.compile(r"environ\.get|getenv|Sys\.getenv|add_argument|\$\{?[A-Z_]+")
NAMED = re.compile(r"""\.name\s*==\s*["']Disconnection["']""")

# 4. Names bound to a directory ABOVE the repo root, and any path built from one.
ABOVE_REPO  = re.compile(r"^\s*([A-Za-z_]\w*)\s*[,=].*\bREPO\b.*\.parent\b")
ABOVE_FILE  = re.compile(r"^\s*([A-Za-z_]\w*)\s*=.*__file__.*\.parents\[(\d+)\]")
def _uses(name):
    return re.compile(r"\{" + name + r"\}/|\bjoin\(\s*" + name + r"\s*,|\b" + name + r"\s*\+\s*[\"']/")


# Lines allowed to carry a literal: the documented defaults of an override, and prose that
# names a path as an example rather than using one.
SKIP_DIR = ("_superseded/", "__pycache__/")


def tracked():
    out = subprocess.run(["git", "-C", str(REPO), "ls-files"],
                         capture_output=True, text=True, check=True).stdout
    for rel in out.splitlines():
        if any(d in rel for d in SKIP_DIR):
            continue
        if Path(rel).suffix in EXTS:
            yield rel


def main():
    findings = []
    for rel in tracked():
        try:
            lines = (REPO / rel).read_text(errors="replace").splitlines()
        except OSError:
            continue
        for i, ln in enumerate(lines, 1):
            if HOME.search(ln):
                findings.append((rel, i, "home-directory literal", ln.strip()))
            # A wrapped call puts the override on an earlier line, so look at the
            # statement, not the line: this one plus the two above it.
            stmt = " ".join(lines[max(0, i - 3):i])
            if ROOT.search(ln) and not OVERRIDE.search(stmt):
                findings.append((rel, i, "data root with no override", ln.strip()))
            if NAMED.search(ln):
                findings.append((rel, i, "depends on the checkout's name", ln.strip()))

        # 4. Two passes: bind the names that point above the root, then find paths
        # built from them. `parents[n]` climbs past the root when n exceeds the
        # number of directories between the repo and this file.
        depth = len(Path(rel).parts) - 1
        outside = set()
        for ln in lines:
            m = ABOVE_REPO.match(ln)
            if m:
                outside.add(m.group(1))
            m = ABOVE_FILE.match(ln)
            if m and int(m.group(2)) > depth:
                outside.add(m.group(1))
        for name in outside:
            use = _uses(name)
            for i, ln in enumerate(lines, 1):
                if use.search(ln):
                    findings.append((rel, i, f"path built above the repo root (via {name})",
                                     ln.strip()))

    for rel, i, what, ln in findings:
        print(f"{rel}:{i}: {what}\n    {ln[:120]}")
    print(f"\n{len(findings)} finding(s)")
    if findings and "--list" not in sys.argv:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
