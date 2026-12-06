# Who Gets the Credit? Women behind and in front of the camera, 1950–2020

> **Final project for DATA 512: Human-Centered Data Science**, University of Washington (MS in Data Science), Autumn 2026. By Sundari Avanthikaa Srinivasan.

## In short
How much of the directing, writing and producing on films has been done by women, 1950 to 2020? Their share rose, then largely stalled in the mid-1990s; in the 2010s women held 11% of director, 14% of writer and 21% of producer credits with known gender (US films). A woman director or writer was associated with a 20 or 17 point higher chance of a film passing the Bechdel test, while the producer result depended on the sample. These are associations from volunteer-rated films, not causal effects.

**Start here:** the full report is [`final_submission/who_gets_the_credit.ipynb`](final_submission/who_gets_the_credit.ipynb) ([PDF](final_submission/who_gets_the_credit.pdf)).

**No data files are included in this repository**, including the pseudonymised tables and samples the report mentions. To re-run anything, download the two datasets from their sources (links in the report) as described under [Data](#data-downloaded-2026-12-01) and [Run it](#run-it).

## Code
Code for every step of the [research plan](A5_research_plan.pdf). The notebooks in [`final_submission/`](final_submission/README.md) have their own run steps.

## Run it
```bash
pip install -r requirements.txt
# raw data (not re-hosted; licences below) go in data/raw/ -- see "Data"
bash run_all.sh        # runs src/01..06, writes outputs/figures, outputs/tables
```

| Script | Plan step | Output |
|---|---|---|
| `src/01_gather_clean.py` | 1–2 gather, define roles/"Hollywood", de-duplicate | `data/processed/*`, `outputs/tables/01_cleaning_log.txt` |
| `src/02_missing_gender_audit.py` | 3 missing-gender audit | `fig1_missing_gender.png`, `02_*.csv` |
| `src/03_trends.py` | 4 RQ1: credit/film share, Wilson CIs, unknown-gender bounds, segmented logistic (BIC) | `fig_trend_*`, `fig_filmshare_*`, `fig_segmented_*`, `03_*.csv` |
| `src/04_compare_datasets.py` | 5 RQ2: Spearman, MAD, Bland–Altman, name-matched confusion + kappa | `fig_rq2_agreement.png`, `04_*.csv` |
| `src/05_bechdel_models.py` | 6 RQ3: logit + AMEs, era interaction, Holm, ordinal, fractional, robustness, coverage | `fig_rq3_coefplot.png`, `05_*.csv/.md` |
| `src/06_robust_inference.py` | Added after review: Wald tests of director vs writer vs producer, director-clustered SEs, popularity/budget controls, inverse-probability weights for being Bechdel-rated, RQ2 change/detrended correlations + equivalence tests | `06_*.csv` |

## Data (downloaded 2026-12-01)
* **Female Representation in Cinema** (Kaggle, vinifm; CC BY-NC-SA 4.0) – `movies.csv`. The file I downloaded has 7,279 rows (plan said 7,634); 6,766 unique films in 1950–2020.
* **Amaral Lab, U.S. movies with gender-disambiguated actors, directors and producers** (figshare 10.6084/m9.figshare.4967876; CC BY 4.0) – `movies.json`.
Place raw files in `data/raw/kaggle/` and `data/raw/figshare/`.

## Decisions
* Hollywood = Kaggle film with ≥1 "United States" production country (4,590 films); all-countries run is reported alongside. Amaral is US-only.
* Roles: director = Director; writer = Screenplay/Writer/Story (Novel only in a sensitivity run); producer = Producer; executive producer separate. Amaral producer roles are matched by the base title ("producer", "executive producer"); uncredited roles dropped. One person once per role per film.
* Credit share = women ÷ credits with known gender (non-binary counts as known, not woman – n is tiny). Missing gender is never guessed; bounds treat all unknowns as men / as women.
* Film share denominator = films with ≥1 credit in that role.
* Segmented logistic: breakpoints chosen by BIC on year-level counts (0, 1 or 2 breakpoints, ≥10 yrs from ends/each other); slopes re-estimated on credit-level data with film-clustered SEs.
* Bechdel pass = score 3. The 2020s (very few films) are pooled into the 2010s decade control. Holm correction over the three crew coefficients.
* Name matching for person-level agreement: accent/punctuation-stripped exact name within film and role.

## Headline results (see `outputs/tables`)
* **Missing gender is modest**: Kaggle US – directors 4.9%, writers 15.7%, producers 19.8%, exec producers 26.9% unknown overall; only exec producers in the 2010s exceed one-third. Amaral <2%.
* **RQ1**: women's share rose in every role but with a clear break in the mid-1990s: directors ~0.4% (1950) → ~10% (1995) then flat (OR/decade 1.03, CI 0.88–1.21); producers ~0.8% → 18% then 1.09/decade (0.99–1.19); writers flat until the mid-1980s, a jump 1986–96, then flat. Directors were lowest in every decade, but producers were highest only from the 1980s (writers led before that), so H1's ordering holds only partly.
* **RQ2**: yearly series correlate at ρ=0.76 (directors) / 0.90 (producers) on all films and 0.98 / 0.96 on matched films, mean absolute gap 0.4–1.2 pp on matched films. H2's ρ>0.8 holds except directors-on-all-films. Person-level: kappa on people with gender in both sources = 0.97 (directors), 0.99 (producers); disagreement is almost entirely Kaggle "unknown" where Amaral has a gender (kappa incl. unknown: 0.77 / 0.66).
* **RQ3** (associations only): ≥1 woman director → odds ×2.7 (+19.7 pp pass); ≥1 woman writer → ×2.2 (+16.5 pp); ≥1 woman producer → ×1.10 (n.s., Holm p=0.20). **H3's writer prediction is not supported.** The director estimate is larger, but director and writer do not differ significantly (see Stronger inference). Robust across ordinal, drop-unknown, all-countries etc. Producer link was larger before 1990 (OR 1.7) than after (1.06; interaction p=0.09).
* **Coverage**: Bechdel-rated films are only ~14–33% of all US films per decade (Amaral), so results describe rated, better-known films.
* Rough check vs Celluloid Ceiling 2024 (top-250 only, not comparable): this data 2015–20 gives 11% directors / 15% writers / 23% producers vs 16 / 20 / 27.
* Amaral-only check of RQ1: same mid-90s break; after 1996 the director share is flat-to-*declining* (OR/decade 0.81, CI 0.68–0.96, through 2011), producers stall (0.92, CI 0.83–1.03).

## Stronger inference (`06_robust_inference.py`) – what changed
* **H3 (which role matters most) is now formally tested.** Director vs writer odds ratios do not differ significantly in any specification (ratio of ORs 1.06–1.59, p = 0.16–0.77). Both are clearly higher than producer (p<0.05 in all but the weighted writer-vs-producer test). So: "women directors and writers are each linked to higher pass rates, producers much less so"; **do not claim directors are stronger than writers, nor that writers are strongest (H3 not supported as written).**
* **Clustering by director barely moves the CIs** (70% of films share a director with another rated film, but outcomes vary within director). Director OR 2.66 (1.94–3.63), writer 2.19 (1.78–2.69).
* **Popularity/budget controls** shrink the director OR to 2.34 (1.72–3.19); writer stays 2.20; producer 1.17 (1.00–1.37, p=0.051).
* **Weighting for the chance of being rated** (selection model on all Amaral US films, AUC 0.77; 2,547 films 1950–2011): director OR 2.9 (1.8–4.8), writer 1.8 (1.3–2.5), producer 1.4 (1.1–1.8). The producer link appears in this subset even unweighted (1.27), so **treat the producer result as sample-dependent, not as "no effect".** The director and writer associations hold in every version.
* **RQ2 is weaker than the first analysis suggested for "all films".** Level correlations (ρ 0.76–0.90) are inflated by the shared upward trend. On year-to-year changes, ρ is 0.21 (directors) and 0.22 (producers) on all films (block-bootstrap CIs include 0), versus 0.90 and 0.58 on matched films. The all-films gap comes from the two files covering different films, not from different gender coding. On matched films the weighted mean gap is +0.2 pp (directors) and −0.7 pp (producers); equivalence within ±2 pp is shown (TOST p<0.001), within ±1 pp for directors only. Person-level agreement (kappa 0.97–0.99 when both known) is unchanged.

## Data governance
Licences, copyright, handling rules, data model and model card: see [DATA_GOVERNANCE.md](DATA_GOVERNANCE.md).
