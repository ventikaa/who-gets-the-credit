"""Steps 1-2: read both raw datasets, apply the definitions in the research plan,
and write tidy credit-level and film-level tables to data/processed/.

Definitions (see README):
  Hollywood = film with >=1 US production country (Kaggle); Amaral is US-only.
  director = TMDB 'Director'; writer = 'Screenplay'|'Writer'|'Story' ('Novel' kept
  separately for a sensitivity check); producer = 'Producer'; exec_producer =
  'Executive Producer'. One person counted once per role per film.
"""
import ast, json, re
import pandas as pd
from common import *

log = []

# ---------------------------------------------------------------- Kaggle / TMDB
k = pd.read_csv(RAW / "kaggle" / "movies.csv")
log.append(f"Kaggle raw rows: {len(k)}")
k["imdb_id"] = "tt" + k.imdbid.astype(int).astype(str).str.zfill(7)
dups = k.imdb_id.duplicated().sum()
k = k.drop_duplicates("imdb_id", keep="first")
log.append(f"Kaggle duplicate IMDb ids dropped: {dups}")
k = k[k.year.between(START, END_MAIN)].copy()
log.append(f"Kaggle films {START}-{END_MAIN}: {len(k)}")
k["us"] = k.production_countries.fillna("").str.contains("United States")
log.append(f"Kaggle US-produced films in window: {int(k.us.sum())}")

GMAP = {0: "unknown", 1: "female", 2: "male", 3: "nonbinary"}
JOBMAP = {"Director": "director", "Screenplay": "writer", "Writer": "writer",
          "Story": "writer", "Novel": "novel", "Producer": "producer",
          "Executive Producer": "exec_producer"}

credit_rows, film_rows = [], []
for r in k.itertuples():
    for c in ast.literal_eval(r.crew):
        role = JOBMAP.get(c.get("job"))
        if role:
            credit_rows.append((r.imdb_id, r.year, role, c["id"], c["name"],
                                GMAP.get(c.get("gender"), "unknown")))
    cast = sorted(ast.literal_eval(r.cast), key=lambda c: c.get("order", 999))[:10]
    g = [GMAP.get(c.get("gender"), "unknown") for c in cast]
    film_rows.append((r.imdb_id, g.count("female"), g.count("male") + g.count("nonbinary"),
                      g.count("unknown"), len(cast)))
cr = pd.DataFrame(credit_rows, columns=["imdb_id", "year", "role", "person_id", "name", "gender"])
n0 = len(cr)
cr = cr.drop_duplicates(["imdb_id", "role", "person_id"])
log.append(f"Kaggle credits parsed: {n0}; after once-per-person-per-role-per-film: {len(cr)}")
cast_df = pd.DataFrame(film_rows, columns=["imdb_id", "cast10_f", "cast10_m", "cast10_unk", "cast10_n"])
films_k = k[["imdb_id", "title", "year", "bt_score", "dubious", "genres", "us", "budget", "vote_count", "popularity", "revenue"]].merge(cast_df, on="imdb_id")
films_k["genres"] = films_k.genres.apply(lambda s: "|".join(ast.literal_eval(s)) if isinstance(s, str) else "")
films_k.to_csv(PROC / "films_kaggle.csv.gz", index=False)
cr.to_csv(PROC / "credits_kaggle.csv.gz", index=False)

# ---------------------------------------------------------------- Amaral / IMDb
mv = json.load(open(RAW / "figshare" / "movies.json"))
log.append(f"Amaral films (all years): {len(mv)}")
AG = {"male": "male", "female": "female"}
rows, frows = [], []
for m in mv:
    if not (START <= m["year"] <= END_SECOND):
        continue
    frows.append((m["_id"], m["year"], m["title"], "|".join(m.get("genre", [])), m.get("gender_percent")))
    for d in m.get("director", []):
        rows.append((m["_id"], m["year"], "director", d["url"], d["name"], AG.get(d.get("gender"), "unknown")))
    for p in m.get("producer", []):
        role = p.get("role", "").lower()
        if "uncredited" in role:
            continue
        base = re.split(r"[(:]", role)[0].strip()
        if base in ("producer", "executive producer / producer"):
            rr = "producer"
        elif base == "executive producer":
            rr = "exec_producer"
        else:
            continue
        rows.append((m["_id"], m["year"], rr, p["url"], p["name"], AG.get(p.get("gender"), "unknown")))
ca = pd.DataFrame(rows, columns=["imdb_id", "year", "role", "person_id", "name", "gender"])
n0 = len(ca)
ca = ca.drop_duplicates(["imdb_id", "role", "person_id"])
log.append(f"Amaral credits {START}-{END_SECOND}: {n0}; after de-duplication: {len(ca)}")
films_a = pd.DataFrame(frows, columns=["imdb_id", "year", "title", "genres", "actor_pct_women"])
log.append(f"Amaral films {START}-{END_SECOND}: {len(films_a)}")
films_a.to_csv(PROC / "films_amaral.csv.gz", index=False)
ca.to_csv(PROC / "credits_amaral.csv.gz", index=False)

dl = (RAW / "download_date.txt").read_text().strip() if (RAW / "download_date.txt").exists() else "unknown"
log.append(f"Download date (both datasets): {dl}")
(TAB / "01_cleaning_log.txt").write_text("\n".join(log))
print("\n".join(log))
