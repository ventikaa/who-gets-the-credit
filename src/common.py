"""Shared paths, constants and helpers for the DATA 512 final project."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
OUT = ROOT / "outputs"
FIG, TAB = OUT / "figures", OUT / "tables"
for _p in (PROC, FIG, TAB):
    _p.mkdir(parents=True, exist_ok=True)

START, END_MAIN, END_SECOND = 1950, 2020, 2011
MISSING_FLAG = 1 / 3          # flag decades where >1/3 of credits have no gender

ROLES_MAIN = ["director", "writer", "producer", "exec_producer"]
ROLE_LABEL = {"director": "Directors", "writer": "Writers",
              "producer": "Producers", "exec_producer": "Executive producers"}

# Okabe-Ito colourblind-safe palette
PAL = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "pink": "#CC79A7",
     "red": "#D55E00", "sky": "#56B4E9", "yellow": "#F0E442", "grey": "#666666"}
ROLE_COLOR = {"director": PAL["blue"], "writer": PAL["green"],
              "producer": PAL["orange"], "exec_producer": PAL["pink"]}

DATASETS = {
    "K_US":  "Female Representation in Cinema (Kaggle/TMDB), US-produced films",
    "K_ALL": "Female Representation in Cinema (Kaggle/TMDB), all countries",
    "AMARAL": "Amaral Lab (figshare/IMDb), US films",
}


def wilson(k, n, z=1.96):
    """95% Wilson score interval; vectorised. Returns (lo, hi) as fractions."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = k / n
        den = 1 + z**2 / n
        centre = (p + z**2 / (2 * n)) / den
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return np.where(n > 0, centre - half, np.nan), np.where(n > 0, centre + half, np.nan)


def decade(y):
    return (y // 10) * 10


def norm_name(s):
    import unicodedata, re
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", s)


def style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 200, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": .25, "font.size": 9,
        "axes.titlesize": 10, "axes.titleweight": "bold"})


def load(ds):
    """Return (credits, films, roles, last_year) for a dataset key."""
    if ds == "AMARAL":
        cr = pd.read_csv(PROC / "credits_amaral.csv.gz")
        fl = pd.read_csv(PROC / "films_amaral.csv.gz")
        return cr, fl, ["director", "producer", "exec_producer"], END_SECOND
    cr = pd.read_csv(PROC / "credits_kaggle.csv.gz")
    fl = pd.read_csv(PROC / "films_kaggle.csv.gz")
    if ds == "K_US":
        fl = fl[fl.us]
        cr = cr[cr.imdb_id.isin(fl.imdb_id)]
    return cr, fl, ROLES_MAIN, END_MAIN


def yearly(cr, fl, roles, last):
    """Yearly counts per role: credits by gender, film share inputs."""
    out = []
    nfilms = fl.groupby("year").size()
    for role in roles:
        c = cr[(cr.role == role) & cr.year.between(START, last)]
        g = c.groupby(["year", "gender"]).size().unstack(fill_value=0)
        for col in ("female", "male", "nonbinary", "unknown"):
            if col not in g:
                g[col] = 0
        g["known"] = g.female + g.male + g.nonbinary
        g["total"] = g.known + g.unknown
        f = c.groupby("imdb_id").agg(year=("year", "first"),
                                     any_f=("gender", lambda s: (s == "female").any()))
        g["films_with_role"] = f.groupby("year").size()
        g["films_with_woman"] = f.groupby("year").any_f.sum()
        g["films_all"] = nfilms
        g["role"] = role
        out.append(g.reset_index())
    y = pd.concat(out).fillna(0)
    return y
