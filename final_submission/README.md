# Who Gets the Credit? Women behind and in front of the camera in Hollywood, 1950 to 2020
Sundari Avanthikaa Srinivasan · DATA 512 · University of Washington · Autumn 2026

## Abstract
**Background.** Discussion of women in film often rests on single-year reports about top-grossing films. **Aim.** To measure women's share of directing, writing and producing credits over seventy years, check it against a second source, and test whether women in those roles are associated with passing the Bechdel test. **Methods.** 4,590 US films (1950-2020) linking crew to Bechdel ratings, checked against 12,312 US films (1950-2011); segmented logistic regression, agreement statistics, and logistic regression with decade and genre controls plus robustness checks. **Results.** Shares rose, then largely stalled in the mid-1990s; in the 2010s women held 11% of director, 14% of writer and 21% of producer credits with known gender. Sources agreed closely on the same people (kappa 0.98 where both record gender), but year-to-year changes across their full film lists correlated weakly (rho about 0.2). A woman director or writer was associated with a 20 or 17 point higher chance of passing the Bechdel test; the producer association depended on the sample; writers were not shown to matter more than directors. **Conclusions.** Gains behind the camera should not be assumed to continue. Findings are associations from volunteer-rated films, not causal effects.

> **Public copy:** the `data/` folder from the course submission (analysis tables, samples and their notes) is not included here. The notebooks show their saved results, but to re-run them you need to download the data and follow the steps under [How to run](#how-to-run).

## What is here
| File | Contents |
|---|---|
| `who_gets_the_credit.ipynb` / `.pdf` | Main report: text, code, results, charts |
| `data_preparation.ipynb` / `.pdf` | Helper notebook: raw files to analysis tables |
| `outputs/figures/`, `outputs/tables/` | All graphics and result tables |
| `requirements.txt` | Python packages |

## How to run
Run these from the `final_submission/` folder.

1. Download the two datasets listed below and save them as `data/raw/kaggle/movies.csv` and `data/raw/figshare/movies.json`. Optionally, put the download date in `data/raw/download_date.txt`.
2. Install the packages, plus Jupyter: `pip install -r requirements.txt jupyter`
3. Build the analysis tables in `data/analysis/`:
```bash
jupyter nbconvert --to notebook --execute --inplace data_preparation.ipynb
```
4. Run the main report:
```bash
jupyter nbconvert --to notebook --execute --inplace who_gets_the_credit.ipynb
```

Newer downloads of the datasets may give slightly different numbers from those in the report (original download: 2026-12-01).

## Data sources, licences and terms
Both downloaded 2026-12-01. No data files are redistributed in this repository.

| Resource | Links | Licence / terms |
|---|---|---|
| Female Representation in Cinema (vinifm) | [dataset](https://www.kaggle.com/datasets/vinifm/female-representation-in-cinema) · [Kaggle terms](https://www.kaggle.com/terms) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| BechdelTest.com (ratings within the file) | [site](https://bechdeltest.com) · [API documentation](https://bechdeltest.com/api/v1/doc) | [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/) |
| The Movie Database (credits within the file) | [site](https://www.themoviedb.org/) · [API documentation](https://developer.themoviedb.org/) | [API Terms of Use](https://www.themoviedb.org/api-terms-of-use) |
| Amaral Lab: U.S. movies with gender-disambiguated actors, directors, and producers | [figshare](https://doi.org/10.6084/m9.figshare.4967876) · [related paper](https://doi.org/10.1371/journal.pone.0229662) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| IMDb (underlies the Amaral data) | [conditions of use](https://www.imdb.com/conditions) · [non-commercial datasets](https://developer.imdb.com/non-commercial-datasets/) | IMDb Conditions of Use |
| Celluloid Ceiling 2024 (cited figures) | [report](https://womenintvfilm.sdsu.edu/wp-content/uploads/2025/01/2024-Celluloid-Ceiling-Report.pdf) | Copyrighted; figures quoted with citation |

This product uses the TMDB API but is not endorsed or certified by TMDB.

**Use limits.** Non-commercial coursework only. Open questions before any wider release: whether TMDB's restriction on machine-learning use covers regression on a third-party copy, and whether the Kaggle uploader could relicense TMDB content. No licence has been chosen for the code.

## Ethics and data handling
Gender is recorded or inferred by others and is never guessed by this project. Results are aggregate only. Person names and ids are replaced by codes; film ids remain, so the tables are pseudonymised, not anonymous.

## Libraries
[pandas](https://pandas.pydata.org/docs/) · [NumPy](https://numpy.org/doc/) · [SciPy](https://docs.scipy.org/doc/scipy/) · [statsmodels](https://www.statsmodels.org/stable/) · [scikit-learn](https://scikit-learn.org/stable/) · [Matplotlib](https://matplotlib.org/stable/)
