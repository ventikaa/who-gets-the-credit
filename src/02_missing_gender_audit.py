"""Step 3: how much gender is missing, by role and decade, in both datasets."""
import matplotlib.pyplot as plt
from common import *
style()

rows = []
for ds in ("K_US", "K_ALL", "AMARAL"):
    cr, fl, roles, last = load(ds)
    y = yearly(cr, fl, roles, last)
    y["decade"] = decade(y.year)
    d = y.groupby(["role", "decade"])[["unknown", "total", "female", "known"]].sum().reset_index()
    d["dataset"] = ds
    d["pct_unknown"] = d.unknown / d.total
    d["flag_gt_third"] = d.pct_unknown > MISSING_FLAG
    rows.append(d)
aud = pd.concat(rows)
aud.to_csv(TAB / "02_missing_gender_by_role_decade.csv", index=False)
print(aud[aud.flag_gt_third][["dataset", "role", "decade", "total", "pct_unknown"]].round(3).to_string(index=False))
print("\nOverall % unknown by dataset/role:")
print((aud.groupby(["dataset", "role"])[["unknown", "total"]].sum().pipe(lambda d: (d.unknown / d.total).round(3))))

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
TITLES = {"K_US": "Main data, US films", "K_ALL": "Main data, all countries", "AMARAL": "Amaral data, US films"}
for ax, ds in zip(axes, ("K_US", "K_ALL", "AMARAL")):
    d = aud[aud.dataset == ds]
    for role in ROLE_LABEL:
        g = d[(d.role == role) & (d.total >= 5)]
        if len(g):
            ax.plot(g.decade, g.pct_unknown * 100, marker="o", color=ROLE_COLOR[role], lw=2, label=ROLE_LABEL[role])
    ax.axhline(MISSING_FLAG * 100, color=PAL["grey"], ls="--", lw=1)
    ax.text(1950, MISSING_FLAG * 100 + 1, "one-third threshold", color=PAL["grey"], fontsize=8)
    ax.set_title(TITLES[ds]); ax.set_xlim(1946, 2014); ax.set_ylim(-1, 40)
axes[0].set_ylabel("Credits with no recorded gender (%)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, -.07))
fig.suptitle("Missing gender by role and decade", y=1.03, fontweight="bold")
fig.savefig(FIG / "fig1_missing_gender.png")
