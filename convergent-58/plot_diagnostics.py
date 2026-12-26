"""Rebuild the public figure from two aggregate CSVs. Requires matplotlib."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path(__file__).resolve().parent
def rows(name):
    with (root / "diagnostics" / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

grid = rows("budget_grid.csv")
audit = rows("human_audit_strata.csv")
budget = [int(row["budget"]) for row in grid]
assert [int(r["rated_n"]) for r in audit] == [58, 46, 94]
assert [int(r["human_critical_n"]) for r in audit] == [29, 1, 2]
navy, teal, amber, muted = "#142F49", "#00776D", "#AE4B13", "#41576D"
plt.rcParams.update({"font.size": 11, "text.color": navy, "axes.labelcolor": muted,
                     "xtick.color": muted, "ytick.color": muted, "axes.edgecolor": "#CBD6DF"})
fig = plt.figure(figsize=(12, 6.6), facecolor="white")
fig.text(.06, .91, "Finding criticism in 1,515 batik workshop reviews", size=20, weight="bold")
fig.text(.06, .85, "The rankings use provisional labels. A separate blinded audit checked a stratified sample.", color=muted, size=12)
a = fig.add_axes([.08, .26, .43, .43])
b = fig.add_axes([.65, .26, .31, .43])
for ax in (a, b):
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
fig.text(.06, .75, "A    Cases reached by reading budget", size=14, weight="bold")
fig.text(.58, .75, "B    Cases identified by one reader", size=14, weight="bold")
a.grid(axis="y", color="#E1E8EC")
a.axvline(76,color=muted,ls=":",lw=1.3)
for key, label, color, ls in [("inverse_stars","Ratings",navy,"--"),("word_char_lr","Text",teal,"-"),
                              ("stars_then_combined","Ratings, then text",amber,"-.")]:
    vals = [float(r[key]) for r in grid]
    a.plot(budget, vals, label=label, color=color, lw=2.3, ls=ls)
    a.scatter(76, vals[budget.index(76)], color=color, s=22)
a.set(xlim=(0,303), ylim=(0,52), xticks=[0,76,152,225,303], xlabel="Reviews read", ylabel="Critical reviews reached")
a.legend(loc="upper left", frameon=False, fontsize=9)
b.grid(axis="x", color="#E1E8EC")
b.set(xlim=(0,.64), ylim=(-.5,2.5),yticks=[],xticks=[0,.2,.4,.6],xlabel="Share judged critical within each group")
b.xaxis.set_major_formatter(PercentFormatter(1))
for y,row,name in zip([2,1,0],audit,["Provisional critical","Provisional non-critical, below five stars","Provisional non-critical, five stars"]):
    k,n = int(row["human_critical_n"]),int(row["rated_n"])
    b.barh(y-.08,k/n,.23,color=teal)
    b.text(0,y+.17,name,fontsize=10,weight="bold")
    b.text(k/n+.018,y-.08,f"{k}/{n}",va="center",fontsize=11)
fig.text(.06,.10,"At 76 reads, ratings yield 24.1 cases on average, text 23 and the exploratory tie-breaker 25.",size=11,weight="bold")
fig.text(.06,.052,"The audit covers 198 rated reviews and two abstentions. Panel B shows unweighted counts, not population estimates.",color=muted,size=10)
fig.savefig(root/"screening-audit.png",dpi=150)
