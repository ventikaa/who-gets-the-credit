"""One clean headline chart for the 3-minute talk (decade-level women's share of credits, US films)."""
import sys
import matplotlib.pyplot as plt
from common import *
style()
d = pd.read_csv(TAB / "03_decade_summary.csv")
d = d[(d.dataset == "K_US") & d.role.isin(["director", "writer", "producer"]) & (d.decade <= 2010)]
fig, ax = plt.subplots(figsize=(10, 5.2))
INK = "#1B1B2F"
for role, g in d.groupby("role"):
    ax.plot(g.decade + 5, g.credit_share * 100, lw=4, marker="o", ms=8, color=ROLE_COLOR[role])
    ax.fill_between(g.decade + 5, g.lo * 100, g.hi * 100, color=ROLE_COLOR[role], alpha=.13, lw=0)
    ax.annotate(f"{ROLE_LABEL[role]}\n{g.credit_share.iloc[-1]*100:.0f}%", (g.decade.iloc[-1] + 5, g.credit_share.iloc[-1] * 100),
                xytext=(12, 0), textcoords="offset points", color=ROLE_COLOR[role], fontsize=17, fontweight="bold", va="center")
ax.axvspan(1995, 2020, color="#999", alpha=.10, lw=0)
ax.text(1996.5, 1, "stalled since the mid-1990s", fontsize=15, color="#555", style="italic")
ax.set_xlim(1953, 2032); ax.set_ylim(0, 27)
ax.set_xticks([1955, 1965, 1975, 1985, 1995, 2005, 2015]); ax.set_xticklabels(["1950s", "60s", "70s", "80s", "90s", "2000s", "2010s"], fontsize=15)
ax.set_yticks([0, 10, 20]); ax.set_yticklabels(["0%", "10%", "20%"], fontsize=15)
ax.grid(axis="x", alpha=0); ax.spines["left"].set_visible(False)
ax.set_ylabel("Women's share of credits", fontsize=15)
fig.savefig(sys.argv[1] if len(sys.argv) > 1 else FIG / "fig_talk_headline.png", dpi=200, transparent=False, facecolor="#F6F1E9"); 
