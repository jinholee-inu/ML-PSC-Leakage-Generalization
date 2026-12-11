"""Repository-relative paths for the revision analyses.

Expected layout (this folder is <repo>/revision/code):
  <repo>/data/      frozen cohort index, split manifest, and the raw database CSV (downloaded separately)
  <repo>/code/      archived analysis code (psc_baseline_validation.py, catboost/...)
  <repo>/results/   archived results of the original analyses
  <repo>/revision/  this revision package (code, results, figures)
Set the environment variable PSC_REPO to override the repository root.
"""
import os, sys
from pathlib import Path

REPO = Path(os.environ.get("PSC_REPO", Path(__file__).resolve().parents[2]))
REV = REPO / "revision"
DATA = REPO / "data"
ARCH = REPO / "results"
RES = REV / "results"
FIGS = REV / "figures"
CACHE = REV / "cache"
for d in (RES, FIGS, FIGS / "si", CACHE):
    d.mkdir(parents=True, exist_ok=True)
RES_S = str(RES) + "/"
FIG_S = str(FIGS) + "/"
for d in (REPO / "code", REPO / "code" / "catboost", Path(__file__).resolve().parent):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
