"""Regenerate the README chart from the two aggregate results files."""
import csv
import json
import matplotlib.pyplot as plt
from evaluate import RESULTS, verify

verify()
with (RESULTS / "history.csv").open() as f:
    rows = list(csv.DictReader(f))
data = json.loads((RESULTS / "test.json").read_text())
navy, teal, gray = "#192f53", "#007968", "#496078"
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")
for ax in (a, b):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=gray, pad=6)
    ax.set_axisbelow(True)
a.grid(axis="y", color="#e1e9ee")
a.axvspan(0.6, 2.5, color="#eff3f7")
a.set_title("Validation F1 for the fake class", loc="left", weight="bold", color=navy, pad=15)
b.set_title("Errors on 10,905 test images", loc="left", weight="bold", color=navy, pad=15)
for name, color, delta, marker in [('ConvNeXt-Tiny', teal, .17, 'o'), ('EfficientNetV2-S',navy,-.17,'s')]:
    vals = [float(r["val_f1"]) for r in rows if r["model"] == name]
    a.plot(range(1,9), vals, marker=marker, label=name, color=color, lw=2, ms=5)
    (tp, fn), (fp, tn) = data[name]["matrix"]
    bars=b.barh([1+delta,delta], [fp,fn], color=color, height=.28)
    b.bar_label(bars, padding=5, color=color, weight="bold", fmt=lambda v:f"{v:,.0f}")
a.set(xlim=(.6,8.3),ylim=(.71,1.01),xticks=range(1,9), xlabel="Epoch   ·   Full fine-tuning starts at epoch 3")
a.legend(frameon=False,loc="lower right")
b.set(yticks=[0,1],yticklabels=["Fake classified\nas real","Real classified\nas fake"],xticks=[], xlim=(0,1650))
fig.savefig(RESULTS / "comparison.png",dpi=175)
