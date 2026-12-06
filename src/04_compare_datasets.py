"""Step 5 (RQ2): do the Kaggle/TMDB and Amaral/IMDb datasets agree?"""
import warnings
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from common import *
style(); warnings.filterwarnings("ignore")

kc, kf, _, _ = load("K_US"); ac, af, _, _ = load("AMARAL")
ids_both = set(kf.imdb_id) & set(af.imdb_id)
print(f"Films: Kaggle US {len(kf)}, Amaral {len(af)}, matched by IMDb id {len(ids_both)}")

def series(cr, fl, role, restrict=None):
    if restrict is not None:
        cr, fl = cr[cr.imdb_id.isin(restrict)], fl[fl.imdb_id.isin(restrict)]
    y = yearly(cr, fl, [role], END_SECOND)
    y = y[y.year <= END_SECOND]
    y["share"] = y.female / y.known.replace(0, np.nan)
    return y.set_index("year")[["share", "known", "female", "unknown", "total"]]

rows, ba = [], {}
for role in ("director", "producer"):
    for scope, restrict in (("all films in each dataset", None), ("matched films only", ids_both)):
        k, a = series(kc, kf, role, restrict), series(ac, af, role, restrict)
        j = k.join(a, lsuffix="_k", rsuffix="_a", how="inner")
        j = j[(j.known_k >= 10) & (j.known_a >= 10)]
        rho, p = spearmanr(j.share_k, j.share_a)
        d = (j.share_k - j.share_a) * 100
        rows.append(dict(role=role, scope=scope, years=len(j), spearman_rho=rho, p=p,
                         mean_abs_diff_pp=d.abs().mean(), mean_diff_pp_kaggle_minus_amaral=d.mean(),
                         within_3pp=(d.abs() <= 3).mean(), corr_diff_with_year=spearmanr(j.index, d)[0]))
        ba[(role, scope)] = j
ser = pd.DataFrame(rows); ser.to_csv(TAB / "04_series_agreement.csv", index=False)
print(ser.round(3).to_string(index=False))

# is the yearly gap related to missing gender in the Kaggle data?
for role in ("director", "producer"):
    j = ba[(role, "matched films only")].copy()
    j["gap"] = (j.share_k - j.share_a).abs() * 100
    j["miss_k"] = j.unknown_k / j.total_k
    print(role, "Spearman(|gap|, % unknown in Kaggle):", np.round(spearmanr(j.gap, j.miss_k)[0], 3))

# Bland-Altman + overlay
fig, axes = plt.subplots(2, 4, figsize=(15, 7), gridspec_kw={"height_ratios": [1, 1], "hspace": .45})
for c, (role, scope) in enumerate([(r, s) for r in ("director", "producer") for s in ("all films in each dataset", "matched films only")]):
    j = ba[(role, scope)]
    ax = axes[0, c]
    ax.plot(j.index, j.share_k * 100, color=PAL["blue"], lw=2, label="Kaggle/TMDB")
    ax.plot(j.index, j.share_a * 100, color=PAL["orange"], lw=2, label="Amaral/IMDb")
    ax.set_title(f"{ROLE_LABEL[role]}\n{scope}", fontsize=9); ax.set_ylim(0, None)
    if c == 0: ax.set_ylabel("Women's share (%)"); ax.legend(frameon=False, fontsize=8)
    d = (j.share_k - j.share_a) * 100; m = (j.share_k + j.share_a) / 2 * 100
    ax = axes[1, c]; sc = ax.scatter(m, d, c=j.index, cmap="viridis", s=18)
    md, sd = d.mean(), d.std()
    for v, ls in ((md, "-"), (md + 1.96 * sd, "--"), (md - 1.96 * sd, "--")):
        ax.axhline(v, color=PAL["red"], ls=ls, lw=1)
    ax.axhline(0, color="black", lw=.6)
    ax.set_title(f"Mean gap {md:+.1f}, limits {md-1.96*sd:+.1f} to {md+1.96*sd:+.1f}", fontsize=8.5, fontweight="normal")
    ax.set_xlabel("Mean of the two sources (%)")
    if c == 0: ax.set_ylabel("Kaggle − Amaral (pp)")
fig.colorbar(sc, ax=axes[1, :], label="Year", shrink=.8, pad=.01)
fig.suptitle("Women's yearly share of credits in the two datasets, 1950–2011", y=1.02, fontweight="bold", fontsize=11)
fig.savefig(FIG / "fig_rq2_agreement.png"); plt.close(fig)

# ---------------- person-level agreement on matched films
kc2 = kc[kc.imdb_id.isin(ids_both) & kc.role.isin(["director", "producer"]) & (kc.year <= END_SECOND)].copy()
ac2 = ac[ac.imdb_id.isin(ids_both) & ac.role.isin(["director", "producer"])].copy()
for d in (kc2, ac2): d["nm"] = d.name.map(norm_name)
mg = kc2.merge(ac2, on=["imdb_id", "role", "nm"], suffixes=("_k", "_a"))
mg = mg.drop_duplicates(["imdb_id", "role", "nm"])
rate = pd.DataFrame({"kaggle_credits": kc2.groupby("role").size(), "amaral_credits": ac2.groupby("role").size(),
                     "name_matched": mg.groupby("role").size()})
rate["pct_of_kaggle_matched"] = rate.name_matched / rate.kaggle_credits
rate.to_csv(TAB / "04_person_match_rate.csv"); print(rate.round(3))
cats = ["female", "male", "nonbinary", "unknown"]
person = []
for role, g in list(mg.groupby("role")) + [("both roles", mg)]:
    cm = pd.DataFrame(confusion_matrix(g.gender_k, g.gender_a, labels=cats), index=[f"kaggle:{c}" for c in cats],
                      columns=[f"amaral:{c}" for c in cats])
    cm.to_csv(TAB / f"04_confusion_{role.replace(' ', '_')}.csv")
    both = g[(g.gender_k.isin(["female", "male"])) & (g.gender_a.isin(["female", "male"]))]
    kap_all = cohen_kappa_score(g.gender_k, g.gender_a)
    kap_known = cohen_kappa_score(both.gender_k, both.gender_a)
    disagree_known = (both.gender_k != both.gender_a).sum()
    one_unknown = ((g.gender_k == "unknown") ^ (g.gender_a == "unknown")).sum()
    person.append(dict(role=role, matched_people=len(g), kappa_all_categories=kap_all, kappa_both_known=kap_known,
                       both_known=len(both), disagree_when_both_known=disagree_known,
                       exactly_one_unknown=one_unknown, both_unknown=((g.gender_k == "unknown") & (g.gender_a == "unknown")).sum()))
    print(f"\n{role}: confusion (rows=Kaggle, cols=Amaral)"); print(cm)
pd.DataFrame(person).to_csv(TAB / "04_person_agreement.csv", index=False)
print(pd.DataFrame(person).round(3).to_string(index=False))
