"""Step 6 (RQ3): is having women in key crew roles associated with passing the Bechdel test?"""
import warnings
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.stats.multitest import multipletests
from common import *
style(); warnings.filterwarnings("ignore")

cr, fl, _, _ = load("K_US")
fl = fl[fl.bt_score.notna()].copy()
fl["passes"] = (fl.bt_score == 3).astype(int)
fl["decade"] = np.minimum(decade(fl.year), 2010).astype(str)   # 2020 (few films) pooled into 2010s
fl["post1990"] = (fl.year >= 1990).astype(int)
for role, nm in (("director", "w_dir"), ("writer", "w_wri"), ("producer", "w_pro")):
    c = cr[cr.role == role]
    fl[nm] = fl.imdb_id.isin(c[c.gender == "female"].imdb_id).astype(int)
    fl["known_" + role] = fl.imdb_id.isin(c[c.gender != "unknown"].imdb_id)
fl["top10_known"] = fl.cast10_f + fl.cast10_m
fl["cast_f_share"] = fl.cast10_f / fl.top10_known.replace(0, np.nan)
GENRES = ["Drama", "Comedy", "Thriller", "Action", "Romance", "Crime", "Adventure", "Horror",
          "Science Fiction", "Fantasy", "Family", "Animation", "Mystery", "War", "History", "Music", "Documentary"]
gcols = []
for g in GENRES:
    col = "g_" + g.replace(" ", "_"); fl[col] = fl.genres.fillna("").str.split("|").apply(lambda l, g=g: int(g in l)); gcols.append(col)

print(f"Bechdel-rated US films 1950-2020: {len(fl)}; pass rate {fl['passes'].mean():.3f}")
fl.groupby("decade").agg(n=("passes", "size"), pass_rate=("passes", "mean"), any_woman_director=("w_dir", "mean"),
                         any_woman_writer=("w_wri", "mean"), any_woman_producer=("w_pro", "mean")).to_csv(TAB / "05_sample_by_decade.csv")

RHS = "w_dir + w_wri + w_pro + C(decade) + " + " + ".join(gcols)
NAMES = {"w_dir": "≥1 woman director", "w_wri": "≥1 woman writer", "w_pro": "≥1 woman producer"}

def fit_logit(data, rhs=RHS):
    return smf.logit("passes ~ " + rhs, data=data).fit(disp=0, cov_type="HC1")

def summarize(m, label, data):
    ci = m.conf_int()
    out = []
    ame = m.get_margeff(at="overall", method="dydx", dummy=True).summary_frame()
    for v in NAMES:
        out.append(dict(model=label, predictor=NAMES[v], n=int(m.nobs), odds_ratio=np.exp(m.params[v]),
                        or_lo=np.exp(ci.loc[v, 0]), or_hi=np.exp(ci.loc[v, 1]), p=m.pvalues[v],
                        ame_pp=ame.loc[v, "dy/dx"] * 100, ame_lo=ame.loc[v, "Conf. Int. Low"] * 100,
                        ame_hi=ame.loc[v, "Cont. Int. Hi."] * 100))
    return pd.DataFrame(out)

res = []
main = fit_logit(fl)
r = summarize(main, "Main: logit, decade+genre controls", fl)
r["p_holm"] = multipletests(r.p, method="holm")[1]
res.append(r)
print(main.summary().tables[1].as_text()[:900])

# interaction with era
inter = smf.logit("passes ~ (w_dir + w_wri + w_pro) * post1990 + C(decade) + " + " + ".join(gcols), data=fl).fit(disp=0, cov_type="HC1")
irows = []
for v in NAMES:
    for era, name in ((0, "before 1990"), (1, "1990 and after")):
        L = np.zeros(len(inter.params)); L[list(inter.params.index).index(v)] = 1
        if era: L[list(inter.params.index).index(f"{v}:post1990")] = 1
        b, se = L @ inter.params, np.sqrt(L @ inter.cov_params() @ L)
        irows.append(dict(predictor=NAMES[v], era=name, odds_ratio=np.exp(b), or_lo=np.exp(b - 1.96 * se), or_hi=np.exp(b + 1.96 * se)))
    irows[-1]["interaction_p"] = inter.pvalues[f"{v}:post1990"]
ier = pd.DataFrame(irows); ier.to_csv(TAB / "05_era_interaction.csv", index=False); print(ier.round(3).to_string(index=False))

# robustness
rob = fl.copy()
res.append(summarize(fit_logit(rob[rob.known_director & rob.known_writer & rob.known_producer]), "(c) drop films w/o known gender in any role", rob))
res.append(summarize(fit_logit(rob[rob.dubious == 0]), "Excl. 'dubious' Bechdel ratings", rob))
res.append(summarize(fit_logit(rob[rob.year >= 1970]), "1970-2020 only", rob))
# sensitivity: writer incl. 'Novel' credits
nov = cr[cr.role.isin(["writer", "novel"])]
rob2 = fl.copy(); rob2["w_wri"] = rob2.imdb_id.isin(nov[nov.gender == "female"].imdb_id).astype(int)
res.append(summarize(fit_logit(rob2), "Writer incl. 'Novel' credits", rob2))
# all countries
cr_all, fl_all, _, _ = load("K_ALL")
fa = fl_all[fl_all.bt_score.notna()].copy(); fa["passes"] = (fa.bt_score == 3).astype(int); fa["decade"] = np.minimum(decade(fa.year), 2010).astype(str)
for role, nm in (("director", "w_dir"), ("writer", "w_wri"), ("producer", "w_pro")):
    c = cr_all[cr_all.role == role]; fa[nm] = fa.imdb_id.isin(c[c.gender == "female"].imdb_id).astype(int)
for g in GENRES:
    fa["g_" + g.replace(" ", "_")] = fa.genres.fillna("").str.split("|").apply(lambda l, g=g: int(g in l))
res.append(summarize(fit_logit(fa), "All countries (not just US)", fa))

# (a) ordinal logit on 0-3 score
Xo = pd.get_dummies(fl[["w_dir", "w_wri", "w_pro", "decade"] + gcols], columns=["decade"], drop_first=True).astype(float)
om = OrderedModel(fl.bt_score.astype(int), Xo, distr="logit").fit(method="bfgs", disp=0, maxiter=500)
ocis = om.conf_int()
ord_rows = [dict(model="(a) ordinal logit, score 0-3", predictor=NAMES[v], n=int(om.nobs), odds_ratio=np.exp(om.params[v]),
                 or_lo=np.exp(ocis.loc[v, 0]), or_hi=np.exp(ocis.loc[v, 1]), p=om.pvalues[v]) for v in NAMES]
# (b) fractional logit for cast share of women
fc = fl[fl.top10_known >= 3].copy()
fm = smf.glm("cast_f_share ~ " + RHS, data=fc, family=sm.families.Binomial()).fit(cov_type="HC1")
fci = fm.conf_int()
frac_rows = [dict(model="(b) fractional logit, share of women in top-10 cast", predictor=NAMES[v], n=int(fm.nobs),
                  odds_ratio=np.exp(fm.params[v]), or_lo=np.exp(fci.loc[v, 0]), or_hi=np.exp(fci.loc[v, 1]), p=fm.pvalues[v]) for v in NAMES]
allres = pd.concat(res + [pd.DataFrame(ord_rows), pd.DataFrame(frac_rows)], ignore_index=True)
allres.to_csv(TAB / "05_models_all.csv", index=False)
print(allres.round(3).to_string(index=False))

# plain-language marginal-effects table
t = res[0][["predictor", "n", "ame_pp", "ame_lo", "ame_hi", "odds_ratio", "or_lo", "or_hi", "p", "p_holm"]]
t.to_csv(TAB / "05_main_effects.csv", index=False)
md = ["| Crew role | Change in chance of passing (pp) | 95% CI | Odds ratio (95% CI) | Holm-adjusted p |", "|---|---|---|---|---|"]
for x in t.itertuples():
    md.append(f"| {x.predictor} | {x.ame_pp:+.1f} | {x.ame_lo:+.1f} to {x.ame_hi:+.1f} | {x.odds_ratio:.2f} ({x.or_lo:.2f}-{x.or_hi:.2f}) | {x.p_holm:.3g} |")
(TAB / "05_main_effects.md").write_text("\n".join(md)); print("\n".join(md))

# coefficient plot: the pass/score models together, the cast-share outcome on its own panel
SHORT = {"Main: logit, decade+genre controls": "Main model",
         "(c) drop films w/o known gender in any role": "Only films with known gender",
         "Excl. 'dubious' Bechdel ratings": "Without disputed ratings",
         "1970-2020 only": "1970 to 2020 only",
         "Writer incl. 'Novel' credits": "Novel authors count as writers",
         "All countries (not just US)": "All countries",
         "(a) ordinal logit, score 0-3": "Full 0–3 score (ordinal)",
         "(b) fractional logit, share of women in top-10 cast": "Main controls"}
KEY = {"≥1 woman director": "director", "≥1 woman writer": "writer", "≥1 woman producer": "producer"}
is_cast = allres.model.str.startswith("(b)")
panels = [(allres[~is_cast], "Passing, or scoring higher on, the Bechdel test"), (allres[is_cast], "Different outcome: share of women in the top-10 cast")]
fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True, gridspec_kw={"height_ratios": [7, 1], "hspace": .22})
for ax, (data_, title) in zip(axes, panels):
    ticks, labs = [], []
    for i, mname in enumerate(data_.model.unique()):
        for j, x in enumerate(data_[data_.model == mname].itertuples()):
            role = KEY[x.predictor]
            ax.errorbar(x.odds_ratio, i * 4 + j, xerr=[[x.odds_ratio - x.or_lo], [x.or_hi - x.odds_ratio]], fmt="o",
                        color=ROLE_COLOR[role], capsize=2, label=ROLE_LABEL[role] if i == 0 else None)
        ticks.append(i * 4 + 1); labs.append(SHORT[mname])
    ax.axvline(1, color="black", lw=.8); ax.set_yticks(ticks); ax.set_yticklabels(labs); ax.invert_yaxis()
    ax.set_title(title, loc="left"); ax.grid(axis="y", alpha=0)
axes[1].set_ylim(2.8, -.8)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.01))
axes[1].set_xlabel("Odds ratio with 95% CI (above 1 = higher)")
fig.suptitle("Crew gender and on-screen representation (associations, not causes)", x=.02, ha="left", y=.97, fontweight="bold")
fig.savefig(FIG / "fig_rq3_coefplot.png"); plt.close(fig)

# sample coverage: Bechdel-rated films vs all US films (Amaral) per decade
_, af, _, _ = load("AMARAL")
cov = pd.DataFrame({"amaral_us_films": af.groupby(decade(af.year)).size(),
                    "bechdel_rated_us_films": fl[fl.year <= END_SECOND].groupby(decade(fl[fl.year <= END_SECOND].year)).size()}).dropna()
cov["coverage_pct"] = cov.bechdel_rated_us_films / cov.amaral_us_films * 100
cov.to_csv(TAB / "05_bechdel_coverage.csv"); print(cov.round(1))
