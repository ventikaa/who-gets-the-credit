"""Improvements to the inference:
 (1) formal Wald tests of director vs writer vs producer coefficients (H3),
 (2) RQ2 agreement on year-to-year CHANGES + equivalence (TOST) + weighted gaps,
 (3) RQ3 with standard errors clustered by director,
 (4) RQ3 with popularity/budget controls and inverse-probability-of-being-rated weights.
"""
import warnings
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from common import *
warnings.filterwarnings("ignore")

# =============================================================== RQ3 data (same as 05)
cr, fl, _, _ = load("K_US")
fl = fl[fl.bt_score.notna()].copy()
fl["passes"] = (fl.bt_score == 3).astype(int)
fl["decade"] = np.minimum(decade(fl.year), 2010).astype(str)
for role, nm in (("director", "w_dir"), ("writer", "w_wri"), ("producer", "w_pro")):
    c = cr[cr.role == role]
    fl[nm] = fl.imdb_id.isin(c[c.gender == "female"].imdb_id).astype(int)
GENRES = ["Drama", "Comedy", "Thriller", "Action", "Romance", "Crime", "Adventure", "Horror", "Science Fiction",
          "Fantasy", "Family", "Animation", "Mystery", "War", "History", "Music", "Documentary"]
gcols = []
for g in GENRES:
    col = "g_" + g.replace(" ", "_"); gcols.append(col)
    fl[col] = fl.genres.fillna("").str.split("|").apply(lambda l, g=g: int(g in l))
fl["log_votes"] = np.log1p(fl.vote_count)
fl["log_budget"] = np.log1p(fl.budget.where(fl.budget > 0, 0))
fl["no_budget"] = (fl.budget <= 0).astype(int)
# cluster id = (first) director; films with no director credit get their own cluster
d1 = cr[cr.role == "director"].sort_values("person_id").drop_duplicates("imdb_id").set_index("imdb_id").person_id
fl["cluster"] = fl.imdb_id.map(d1).fillna(fl.imdb_id.map(lambda x: "none_" + x)).astype(str)
print(f"films {len(fl)}; distinct director clusters {fl.cluster.nunique()}; "
      f"films whose director directed >1 rated film: {(fl.cluster.map(fl.cluster.value_counts()) > 1).mean():.1%}")

BASE = "w_dir + w_wri + w_pro + C(decade) + " + " + ".join(gcols)
CTRL = BASE + " + log_votes + log_budget + no_budget"
NAMES = {"w_dir": "≥1 woman director", "w_wri": "≥1 woman writer", "w_pro": "≥1 woman producer"}

def fit(rhs, data, cluster=False, weights=None):
    kw = dict(cov_type="cluster", cov_kwds={"groups": pd.factorize(data.cluster)[0]}) if cluster else dict(cov_type="HC1")
    if weights is None:
        return smf.logit("passes ~ " + rhs, data=data).fit(disp=0, **kw)
    return smf.glm("passes ~ " + rhs, data=data, family=sm.families.Binomial(), freq_weights=data[weights]).fit(**kw)

def row(m, label, data):
    ci = m.conf_int(); out = []
    for v in NAMES:
        out.append(dict(model=label, predictor=NAMES[v], n=int(len(data)), odds_ratio=np.exp(m.params[v]),
                        or_lo=np.exp(ci.loc[v, 0]), or_hi=np.exp(ci.loc[v, 1]), se_logodds=m.bse[v], p=m.pvalues[v]))
    return out

def contrasts(m, label):
    out = []
    for a, b in (("w_dir", "w_wri"), ("w_dir", "w_pro"), ("w_wri", "w_pro")):
        L = pd.Series(0.0, index=m.params.index); L[a], L[b] = 1, -1
        diff = float(L @ m.params); se = float(np.sqrt(L @ m.cov_params() @ L)); z = diff / se
        out.append(dict(model=label, contrast=f"{NAMES[a]} vs {NAMES[b]}", ratio_of_odds_ratios=np.exp(diff),
                        lo=np.exp(diff - 1.96 * se), hi=np.exp(diff + 1.96 * se), p=2 * (1 - stats.norm.cdf(abs(z)))))
    return out

rows, cons = [], []
m0 = fit(BASE, fl);                    rows += row(m0, "A. Baseline (robust SE)", fl);               cons += contrasts(m0, "A. Baseline (robust SE)")
m1 = fit(BASE, fl, cluster=True);      rows += row(m1, "B. SEs clustered by director", fl);         cons += contrasts(m1, "B. SEs clustered by director")
m2 = fit(CTRL, fl, cluster=True);      rows += row(m2, "C. + popularity & budget, clustered", fl); cons += contrasts(m2, "C. + popularity & budget, clustered")

# ---- inverse-probability weights for being a Bechdel-rated film
# Selection model fitted on ALL Amaral US films 1950-2011: P(film appears in the Bechdel/TMDB file).
ac, af, _, _ = load("AMARAL")
af = af.copy(); af["rated"] = af.imdb_id.isin(set(fl.imdb_id)).astype(int)
af["decade"] = decade(af.year).astype(str)
for role, nm in (("director", "w_dir"), ("producer", "w_pro")):
    c = ac[ac.role == role]; af[nm] = af.imdb_id.isin(c[c.gender == "female"].imdb_id).astype(int)
af["actor_pct_women"] = af.actor_pct_women.fillna(af.actor_pct_women.median())
af["short"] = af.genres.fillna("").str.contains("Short").astype(int)
for g in GENRES + ["Short"]:
    af["a_" + g.replace(" ", "_")] = af.genres.fillna("").str.split("|").apply(lambda l, g=g: int(g in l))
acols = [c for c in af.columns if c.startswith("a_") and 0 < af[c].mean() < 1 and af[c].sum() >= 20]
sel_rhs = "C(decade) + actor_pct_women + w_dir + w_pro + " + " + ".join(acols)
sel = smf.glm("rated ~ " + sel_rhs, data=af, family=sm.families.Binomial()).fit()
af["p_rated"] = sel.predict(af)
from sklearn.metrics import roc_auc_score
print(f"Selection model (Amaral films -> rated): AUC {roc_auc_score(af.rated, af.p_rated):.3f}; "
      f"rated share {af.rated.mean():.3f}")
sub = fl.merge(af[["imdb_id", "p_rated"]], on="imdb_id")          # rated films that Amaral also knows (<=2011)
sub["w"] = (1 / sub.p_rated); sub["w"] = sub.w.clip(upper=sub.w.quantile(.99)); sub["w"] = sub.w / sub.w.mean()
print(f"IPW sample: {len(sub)} films (1950-2011, in both files); weight range {sub.w.min():.2f}-{sub.w.max():.2f}")
mu = fit(BASE, sub, cluster=True);          rows += row(mu, "D. Same films as E, unweighted", sub)
mw = fit(BASE, sub, cluster=True, weights="w"); rows += row(mw, "E. Weighted for chance of being rated", sub); cons += contrasts(mw, "E. Weighted for chance of being rated")
mwc = fit(CTRL, sub, cluster=True, weights="w"); rows += row(mwc, "F. Weighted + popularity & budget", sub); cons += contrasts(mwc, "F. Weighted + popularity & budget")
cons += contrasts(mu, "D. Same films as E, unweighted")

R = pd.DataFrame(rows); K = pd.DataFrame(cons)
R.to_csv(TAB / "06_rq3_robust_models.csv", index=False); K.to_csv(TAB / "06_rq3_wald_contrasts.csv", index=False)
print("\nRQ3 odds ratios (95% CI):"); print(R.round(3).to_string(index=False))
print("\nWald tests of equal associations (H3: is writer > others?):"); print(K.round(3).to_string(index=False))

# =============================================================== RQ2 improvements
kc, kf, _, _ = load("K_US"); ac_, af_, _, _ = load("AMARAL")
both = set(kf.imdb_id) & set(af_.imdb_id)
def ser(cr_, fl_, role, restrict):
    if restrict is not None:
        cr_, fl_ = cr_[cr_.imdb_id.isin(restrict)], fl_[fl_.imdb_id.isin(restrict)]
    y = yearly(cr_, fl_, [role], END_SECOND); y = y[y.year <= END_SECOND]
    y["share"] = y.female / y.known.replace(0, np.nan)
    return y.set_index("year")[["share", "known"]]

def wcorr(x, y, w):
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    return np.sum(w * (x - mx) * (y - my)) / np.sqrt(np.sum(w * (x - mx) ** 2) * np.sum(w * (y - my) ** 2))

rng = np.random.default_rng(512)
rq2 = []
for role in ("director", "producer"):
    for scope, restrict in (("all films", None), ("matched films", both)):
        j = ser(kc, kf, role, restrict).join(ser(ac_, af_, role, restrict), lsuffix="_k", rsuffix="_a", how="inner")
        j = j[(j.known_k >= 10) & (j.known_a >= 10)]
        d = (j.share_k - j.share_a) * 100
        w = np.minimum(j.known_k, j.known_a).astype(float)
        # changes year to year (consecutive years only)
        dj = j.diff().dropna(); dj = dj[j.index.to_series().diff().loc[dj.index] == 1]
        rho_d, p_d = stats.spearmanr(dj.share_k, dj.share_a)
        # block bootstrap (5-yr blocks) CI for the first-difference correlation
        vals = dj[["share_k", "share_a"]].values; nb = len(vals); bl = 5; boots = []
        for _ in range(2000):
            idx = np.concatenate([np.arange(s, s + bl) % nb for s in rng.integers(0, nb, int(np.ceil(nb / bl)))])[:nb]
            boots.append(stats.spearmanr(vals[idx, 0], vals[idx, 1])[0])
        # detrended levels: residual after a quadratic time trend in each series
        t = j.index.values.astype(float)
        res = lambda s: s - np.polyval(np.polyfit(t, s, 2), t)
        rho_det = stats.spearmanr(res(j.share_k.values), res(j.share_a.values))[0]
        # TOST on weighted mean gap, +/-2 pp and +/-1 pp (block-bootstrap SE for autocorrelated years)
        wm = np.average(d, weights=w)
        bm = []
        for _ in range(2000):
            idx = np.concatenate([np.arange(s, s + bl) % len(d) for s in rng.integers(0, len(d), int(np.ceil(len(d) / bl)))])[:len(d)]
            bm.append(np.average(d.values[idx], weights=w.values[idx]))
        se = np.std(bm)
        tost = {f"tost_p_pm{b}pp": max(1 - stats.norm.cdf((wm + b) / se), stats.norm.cdf((wm - b) / se)) for b in (2, 1)}
        rq2.append(dict(role=role, scope=scope, years=len(j), spearman_levels=stats.spearmanr(j.share_k, j.share_a)[0],
                        spearman_detrended=rho_det, spearman_changes=rho_d, changes_ci_lo=np.percentile(boots, 2.5),
                        changes_ci_hi=np.percentile(boots, 97.5), weighted_corr_levels=wcorr(j.share_k.values, j.share_a.values, w.values),
                        weighted_mean_gap_pp=wm, gap_ci_lo=wm - 1.96 * se, gap_ci_hi=wm + 1.96 * se,
                        weighted_mean_abs_gap_pp=np.average(d.abs(), weights=w), **tost))
Q = pd.DataFrame(rq2); Q.to_csv(TAB / "06_rq2_improved_agreement.csv", index=False)
print("\nRQ2 improved agreement:"); print(Q.round(3).T.to_string())
