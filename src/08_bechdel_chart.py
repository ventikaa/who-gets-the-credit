"""Talk chart: change in chance of passing the Bechdel test, from the main RQ3 model."""
import matplotlib.pyplot as plt
from common import *
style()
t = pd.read_csv(TAB / "05_main_effects.csv")
roles = ["director", "writer", "producer"]
t["role"] = t.predictor.str.split().str[-1]
t = t.set_index("role").loc[roles]
fig, ax = plt.subplots(figsize=(10, 4.2), facecolor="#F6F1E9")
ax.set_facecolor("#F6F1E9")
y = np.arange(3)[::-1]
ax.barh(y, t.ame_pp, color=[ROLE_COLOR[r] for r in roles], height=.6)
ax.errorbar(t.ame_pp, y, xerr=[t.ame_pp - t.ame_lo, t.ame_hi - t.ame_pp], fmt="none", ecolor="#1B1B2F", capsize=5, lw=1.5)
for yy, r in zip(y, t.itertuples()):
    note = f"{r.odds_ratio:.1f}× odds" if r.p_holm < .05 else "not clear"
    ax.text(r.ame_hi + .8, yy, f"{r.ame_pp:+.0f} pts · {note}", va="center", fontsize=14, fontweight="bold")
ax.set_yticks(y); ax.set_yticklabels([f"≥1 woman {r}" for r in roles], fontsize=14)
ax.axvline(0, color="#1B1B2F", lw=1); ax.set_xlim(-3, 38); ax.grid(axis="y", alpha=0)
ax.set_xlabel("Change in chance of passing (percentage points), with 95% CI", fontsize=12)
ax.set_title("Bechdel pass rate and women in key roles (association, not cause)", loc="left", fontsize=14)
fig.savefig(FIG / "fig_talk_bechdel.png", dpi=200, facecolor=fig.get_facecolor())
