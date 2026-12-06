# Data governance, licensing and model documentation

## 1. Sources, licences and copyright
| Source | Used for | Licence / terms | What it means here |
|---|---|---|---|
| Female Representation in Cinema (Kaggle, vinifm) | Crew, cast, genres, Bechdel score | CC BY-NC-SA 4.0 (as listed in the research plan) | Credit the author; non-commercial only; shared adaptations carry the same licence |
| BechdelTest.com ratings (inside the Kaggle file) | RQ3 outcome | CC BY-NC 3.0 | Credit BechdelTest.com; non-commercial only; user comments are not covered (none used) |
| The Movie Database, TMDB (inside the Kaggle file) | Credits and recorded gender | TMDB API Terms of Use | Credit TMDB; no commercial use. The terms also restrict use of TMDB content with machine learning / AI (see open questions) |
| Amaral Lab, U.S. movies with gender-disambiguated actors, directors and producers (figshare 10.6084/m9.figshare.4967876), built from IMDb | Cross-check | CC BY 4.0 | Credit the authors; IMDb's own conditions may also apply to underlying content |
| Lauzen, Celluloid Ceiling 2024 (SDSU) | Cited statistics | Copyrighted report | Figures quoted with citation; no tables or graphics reproduced |

The comic that originated the Bechdel test (Alison Bechdel, *Dykes to Watch Out For*) is cited, not reproduced.

## 2. Handling rules
* Raw data is **not redistributed**. Link to the sources; `data/` is git-ignored.
* `data/processed/` holds person names with recorded gender. It stays local and is never published. The course submission (`final_submission/`) instead carries pseudonymised tables (names and person ids replaced by codes; film ids remain) and a small raw-format sample with names replaced, under the source licences.
* Only aggregated results (year, decade, group of films) appear in `outputs/`, slides and write-ups.
* No individual is singled out by recorded gender. Gender is never inferred from names by this project.
* Coursework and non-commercial use only. Any company use (including acting on this as a real pitch) needs new permissions.
* Downloaded 2026-12-01. To reproduce, re-download from the sources and run `bash run_all.sh`.
* Corrections or takedown requests from a source or a listed person: remove the affected records and re-run.

## 3. Data model
| Table (`data/processed/`) | One row per | Key columns |
|---|---|---|
| `films_kaggle` | film | `imdb_id` (key), year, bt_score (0-3), dubious, genres, us, budget, revenue, popularity, vote_count, top-10 cast gender counts |
| `credits_kaggle` | person x role x film | `imdb_id` (joins films), person_id, name, role, gender, year |
| `films_amaral` | film | `imdb_id` (key), year, genres, actor_pct_women |
| `credits_amaral` | person x role x film | `imdb_id`, person_id, name, role, gender, year |

The two sources join on `imdb_id`; people are matched by normalised name within a film and role.
Lineage: raw files -> `01_gather_clean.py` -> processed tables -> scripts 02-07 -> `outputs/`.

## 4. Model card
| | Trend model (RQ1) | Bechdel model (RQ3) |
|---|---|---|
| Type | Segmented logistic regression, breakpoints chosen by BIC | Logistic regression, decade and genre controls |
| Unit / outcome | Credit; went to a woman | Film; passes Bechdel (score 3) |
| Intended use | Describe historical change | Describe associations |
| **Not for** | Forecasting; judging individuals | Hiring, funding or greenlight decisions about a person or film; causal claims |
| Checks | Film-clustered SEs; two sources | Director-clustered SEs, popularity/budget controls, selection weights, alternative outcomes |
| Known limits | Breakpoint uncertainty not in the CIs | Volunteer-rated sample (14-33% of US films per decade); crude outcome |

## 5. Bias and ethics
* Gender is recorded or inferred by others, mostly as female/male; non-binary and gender-nonconforming people are poorly represented.
* Missing gender is uneven across roles and eras; it is reported and bounded.
* Name-based inference in the Amaral data can misgender people, especially with non-Western names.

## 6. Open questions to confirm before wider release
1. Whether TMDB's machine-learning restriction covers regression analysis of a third-party Kaggle copy. Ask the instructor; do not train predictive or AI models on this data.
2. Whether the Kaggle uploader had the right to relicense TMDB content.
3. Which licence to put on this project's own code (none chosen yet).

Licence references: <https://bechdeltest.com>, <https://www.themoviedb.org/api-terms-of-use>
