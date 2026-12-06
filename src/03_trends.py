"""Step 4 (RQ1): women's share of credits over time, with Wilson CIs, bounds for
missing gender, film share, and segmented (piecewise) logistic regression."""
import itertools, warnings
import matplotlib.pyplot as plt
import statsmodels.api as sm
from common import *
style(); warnings.filterwarnings("ignore")

# ------------------------------------------------------------ yearly shares
def add_measures(y):
    y = y.sort_values(["role", "year"]).copy()
    y["share"] = y.female / y.known.replace(0, np.nan)
    y["lo"], y["hi"] = wilson(y.female, y.known)
    y["bound_lo"] = y.female / y.total.replace(0, np.nan)               # unknown -> men
    y["bound_hi"] = (y.female + y.unknown) / y.total.replace(0, np.nan)  # unknown -> women
    y["film_share"] = y.films_with_woman / y.films_with_role.replace(0, np.nan)
    y["film_lo"], y["film_hi"] = wilson(y.films_with_woman, y.films_with_role)
    y["pct_unknown"] = y.unknown / y.total.replace(0, np.nan)
    for col in ("female", "known", "unknown", "total", "films_with_woman", "films_with_role"):
        y["r_" + col] = y.groupby("role")[col].transform(lambda s: s.rolling(5, center=True, min_periods=3).sum())
    y["roll_share"] = y.r_female / y.r_known
    y["roll_bound_lo"] = y.r_female / y.r_total
    y["roll_bound_hi"] = (y.r_female + y.r_unknown) / y.r_total
    y["roll_film_share"] = y.r_films_with_woman / y.r_films_with_role
    y["decade"] = decade(y.year)
    return y

all_y = []
data = {}
for ds in ("K_US", "K_ALL", "AMARAL"):
    cr, fl, roles, last = load(ds)
    y = add_measures(yearly(cr, fl, roles, last)); y["dataset"] = ds
    all_y.append(y); data[ds] = (cr, fl, roles, last, y)
pd.concat(all_y).to_csv(TAB / "03_yearly_shares.csv", index=False)

# decade summary table
dec = []
for ds, (cr, fl, roles, last, y) in data.items():
    d = y.groupby(["role", "decade"])[["female", "known", "unknown", "total", "films_with_woman", "films_with_role"]].sum().reset_index()
    d["credit_share"] = d.female / d.known
    d["lo"], d["hi"] = wilson(d.female, d.known)
    d["bound_lo"], d["bound_hi"] = d.female / d.total, (d.female + d.unknown) / d.total
    d["film_share"] = d.films_with_woman / d.films_with_role
    d["pct_unknown"] = d.unknown / d.total
    d["flag_missing_gt_third"] = d.pct_unknown > MISSING_FLAG
    d["dataset"] = ds; dec.append(d)
dec = pd.concat(dec); dec.to_csv(TAB / "03_decade_summary.csv", index=False)
print(dec[dec.dataset == "K_US"][["role", "decade", "known", "credit_share", "bound_lo", "bound_hi", "film_share", "pct_unknown"]].round(3).to_string(index=False))

# ------------------------------------------------------------ figures
def trend_fig(ds, kind="credit"):
    cr, fl, roles, last, y = data[ds]
    n = len(roles)
    fig, axes = plt.subplots(2, n, figsize=(3.6 * n, 6), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1.1], "hspace": .12})
    axes = np.atleast_2d(axes).reshape(2, n)
    for j, role in enumerate(roles):
        g = y[y.role == role]; col = ROLE_COLOR[role]
        ax, am = axes[0, j], axes[1, j]
        if kind == "credit":
            ax.fill_between(g.year, g.roll_bound_lo * 100, g.roll_bound_hi * 100, color=col, alpha=.12, lw=0, label="bounds")
            ax.vlines(g.year, g.lo * 100, g.hi * 100, color=col, alpha=.25, lw=1)
            ax.scatter(g.year, g.share * 100, s=9, color=col, alpha=.6)
            ax.plot(g.year, g.roll_share * 100, color=col, lw=2.2)
            ax.set_ylabel("Women's share of credits (%)" if j == 0 else "")
        else:
            ax.vlines(g.year, g.film_lo * 100, g.film_hi * 100, color=col, alpha=.25, lw=1)
            ax.scatter(g.year, g.film_share * 100, s=9, color=col, alpha=.6)
            ax.plot(g.year, g.roll_film_share * 100, color=col, lw=2.2)
            ax.set_ylabel("Films with ≥1 woman in role (%)" if j == 0 else "")
        solid = g[(g.known >= 10) if kind == "credit" else (g.films_with_role >= 10)]
        top = np.nanmax(solid[["roll_share", "share"] if kind == "credit" else ["roll_film_share", "film_share"]].values) * 100
        ax.set_title(ROLE_LABEL[role]); ax.set_ylim(0, top * 1.6)   # scaled to years with >=10 observations
        am.plot(g.year, g.pct_unknown * 100, color=PAL["grey"], lw=1.4)
        am.axhline(MISSING_FLAG * 100, color=PAL["red"], ls="--", lw=.8)
        am.set_ylabel("% gender\nunknown" if j == 0 else ""); am.set_ylim(0, 100)
        for d, gg in g.groupby("decade"):          # flag decades with >1/3 missing
            if gg.unknown.sum() / max(gg.total.sum(), 1) > MISSING_FLAG:
                for a in (ax, am):
                    a.axvspan(d, min(d + 10, last + 1), color=PAL["red"], alpha=.08, lw=0)
    measure = "Women's share of credits" if kind == "credit" else "Films with at least one woman in the role"
    fig.suptitle(f"{measure}, {START}–{last}\n{DATASETS[ds]}", y=1.0, fontweight="bold", fontsize=11)
    fig.savefig(FIG / f"fig_{'trend' if kind=='credit' else 'filmshare'}_{ds}.png"); plt.close(fig)

for ds in data:
    trend_fig(ds, "credit"); trend_fig(ds, "film")

# ------------------------------------------------------------ segmented logistic
def hinge_X(year, bps):
    t = (np.asarray(year, float) - 1985) / 10          # decades from 1985
    cols = [np.ones_like(t), t] + [np.maximum(t - (b - 1985) / 10, 0) for b in bps]
    return np.column_stack(cols)

def grouped_ll_fit(yr, k, n, bps):
    X = hinge_X(yr, bps)
    m = sm.GLM(np.column_stack([k, n - k]), X, family=sm.families.Binomial()).fit()
    p = np.clip(m.predict(X), 1e-12, 1 - 1e-12)
    return float((k * np.log(p) + (n - k) * np.log(1 - p)).sum()), m

def select_breakpoints(g, N):
    yr, k, n = g.year.values, g.female.values, g.known.values
    lo, hi = yr.min() + 10, yr.max() - 10
    res = []
    ll, _ = grouped_ll_fit(yr, k, n, []); res.append((0, (), ll, -2 * ll + 2 * np.log(N)))
    for b in range(lo, hi + 1):
        ll, _ = grouped_ll_fit(yr, k, n, [b]); res.append((1, (b,), ll, -2 * ll + 3 * np.log(N)))
    for b1, b2 in itertools.combinations(range(lo, hi + 1, 2), 2):
        if b2 - b1 >= 10:
            ll, _ = grouped_ll_fit(yr, k, n, [b1, b2]); res.append((2, (b1, b2), ll, -2 * ll + 4 * np.log(N)))
    r = pd.DataFrame(res, columns=["n_break", "breaks", "loglik", "BIC"])
    return r

seg_rows, bic_rows, fit_curves = [], [], {}
for ds in ("K_US", "K_ALL", "AMARAL"):
    cr, fl, roles, last, y = data[ds]
    for role in roles:
        c = cr[(cr.role == role) & cr.year.between(START, last) & (cr.gender != "unknown")].copy()
        c["f"] = (c.gender == "female").astype(int)
        if c.f.sum() < 30:
            continue
        g = c.groupby("year").agg(female=("f", "sum"), known=("f", "size")).reset_index()
        r = select_breakpoints(g, len(c))
        best_by_k = r.loc[r.groupby("n_break").BIC.idxmin()].copy()
        best_by_k["dataset"], best_by_k["role"] = ds, role
        best_by_k["dBIC_vs_linear"] = best_by_k.BIC - best_by_k.BIC.iloc[0]
        bic_rows.append(best_by_k)
        win = best_by_k.loc[best_by_k.BIC.idxmin()]
        bps = list(win.breaks)
        X = hinge_X(c.year, bps)
        m = sm.GLM(c.f.values, X, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(c.imdb_id)[0]})
        edges = [START] + bps + [last]
        for s in range(len(edges) - 1):
            L = np.zeros(len(m.params)); L[1] = 1
            for q in range(s): L[2 + q] = 1
            slope, se = L @ m.params, np.sqrt(L @ m.cov_params() @ L)
            a, b = edges[s], edges[s + 1]
            pa, pb = [1 / (1 + np.exp(-(hinge_X([v], bps) @ m.params)[0])) for v in (a, b)]
            seg_rows.append(dict(dataset=ds, role=role, n_break_chosen=len(bps), segment=f"{a}-{b}",
                                 logodds_per_decade=slope, ci_lo=slope - 1.96 * se, ci_hi=slope + 1.96 * se,
                                 odds_ratio_per_decade=np.exp(slope), or_lo=np.exp(slope - 1.96 * se), or_hi=np.exp(slope + 1.96 * se),
                                 stalled_ci_includes_0=(slope - 1.96 * se) <= 0 <= (slope + 1.96 * se),
                                 fitted_share_start=pa, fitted_share_end=pb, n_credits=len(c)))
        yy = np.arange(START, last + 1)
        fit_curves[(ds, role)] = (yy, 1 / (1 + np.exp(-(hinge_X(yy, bps) @ m.params))), bps)

bic = pd.concat(bic_rows, ignore_index=True); bic.to_csv(TAB / "03_segmented_bic.csv", index=False)
seg = pd.DataFrame(seg_rows); seg.to_csv(TAB / "03_segmented_slopes.csv", index=False)
print("\nBIC-selected breakpoints:")
print(bic.loc[bic.groupby(["dataset", "role"]).BIC.idxmin()][["dataset", "role", "n_break", "breaks", "dBIC_vs_linear"]].to_string(index=False))
print(seg[seg.dataset == "K_US"].round(3)[["role", "segment", "odds_ratio_per_decade", "or_lo", "or_hi", "stalled_ci_includes_0", "fitted_share_start", "fitted_share_end"]].to_string(index=False))

for ds in ("K_US", "AMARAL"):
    cr, fl, roles, last, y = data[ds]
    fig, axes = plt.subplots(1, len(roles), figsize=(3.6 * len(roles), 3.6), sharey=True)
    for ax, role in zip(np.atleast_1d(axes), roles):
        g = y[y.role == role]; col = ROLE_COLOR[role]
        ax.scatter(g.year, g.share * 100, s=9, color=col, alpha=.5)
        if (ds, role) in fit_curves:
            yy, p, bps = fit_curves[(ds, role)]
            ax.plot(yy, p * 100, color="black", lw=2)
            for b in bps: ax.axvline(b, color=PAL["grey"], ls=":", lw=1)
        nb = len(fit_curves.get((ds, role), [0, 0, []])[2])
        ax.set_title(f"{ROLE_LABEL[role]}: {nb} breakpoint{'' if nb == 1 else 's'}")
    np.atleast_1d(axes)[0].set_ylabel("Women's share of credits (%)")
    fig.suptitle(f"Segmented logistic fit, {DATASETS[ds]}", y=1.03, fontweight="bold")
    fig.savefig(FIG / f"fig_segmented_{ds}.png"); plt.close(fig)

# ------------------------------------------------------------ rough check vs Celluloid Ceiling 2024
cc = {"director": 16, "writer": 20, "producer": 27}
cr, fl, roles, last, y = data["K_US"]
chk = y[(y.year >= 2015) & y.role.isin(cc)].groupby("role")[["female", "known"]].sum()
chk["this_data_2015_2020_pct"] = chk.female / chk.known * 100
chk["celluloid_ceiling_2024_pct"] = pd.Series(cc)
chk.to_csv(TAB / "03_celluloid_ceiling_check.csv")
print("\nRough check vs Celluloid Ceiling (top-250, 2024; not directly comparable):"); print(chk.round(1))
