"""
uas_arc_regression.py: runs a linear regression to assess if
fine-tuning reduces UAS more for longer dependencies

Steps:
	- load the saved predictions
	- build the word-level data
	- fit one regression per layer and over layers 9-12 
	- saves results to tables and produces a figure

Output:
	table and figure of regression results
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

# variables to store relevant settings
models = ["pretrained", "sst2", "mnli"]
task_names = {"sst2": "SST-2", "mnli": "MNLI"}
focus_layers = [9, 10, 11, 12]

robustness_max_arc = 12

# used for figure so each plotted average us reasonably stable
min_words_to_plot = 50

# colours and markers for each task
colours = {"sst2": "tab:blue", "mnli": "lightseagreen"}
markers = {"sst2": "*", "mnli": "^"}

# load the saved test predictions
saved = {m: np.load(f"results/probe_predictions_{m}.npz") for m in models}
reference = saved["pretrained"]
for m in models:
	for key in ["gold_real", "arc", "is_punct", "sentence", "layers"]:
		# check the predictions describe the same words in the same order
		assert np.array_equal(saved[m][key], reference[key]), f"{m}: {key} differs" 

# store the gold real heads for the pretrained model
gold = reference["gold_real"]
layers = list(reference["layers"])

# use words that have a head and are not punctuation
use = (~reference["is_punct"]) & (reference["arc"] >= 1)
arc = reference["arc"][use]
sentence = reference["sentence"][use]
print(f"{use.sum()} test words used (no punctuation, no root); "
      f"arc lengths {arc.min()} - {arc.max()}")
correct = {m: {layer: (saved[m]["predictions_real"][row] == gold)[use] for row, layer in enumerate(layers)} for m in models}

parts = []
for layer in focus_layers:
	for task in ["sst2", "mnli"]:
		parts.append(pd.DataFrame({
			"layer": layer,
			"SST2": int(task == "sst2"),
			"arc_length": arc,
			"decrease": 100 * (correct["pretrained"][layer].astype(int) - correct[task][layer].astype(int)),
			"sentence": sentence,
		}))

parts_df  = pd.concat(parts, ignore_index=True)

# regression formula
formula = "decrease ~ arc_length * SST2"

def fit(data, formula):
	"""
		Fit an OLS regression with standard errors that are clustered by sentence
		parameters
			- data: word-level rows one per layer, task and word
			- formula: regression forumla
		returns
			- statsmodels Regression results
	"""
	return smf.ols(formula, data=data).fit(cov_type="cluster", cov_kwds={"groups": data["sentence"]})


fits = {}
fits["layers 9-12 pooled"] = fit(parts_df, formula + "+ C(layer)")
short = parts_df[parts_df["arc_length"] <= robustness_max_arc]
fits[f"layers 9-12 pooled, arcs up to {robustness_max_arc} only"] = fit(short, formula + " + C(layer)")


def slope_rows(result):
	"""
		Estimates each task's arc length slope and test whether it's zero
		parameter
			- result: statsmodels Regression results
		return
			- out: list of tuple with two rows, one for MNLI's slope and another for SST-2's slope
	"""
	out = []
	for name, test in [("MNLI slope (b1)", "arc_length = 0"), ("SST-2 slope (b1 + b3)", "arc_length + arc_length:SST2 = 0")]:
		t = result.t_test(test)
		low, high = t.conf_int()[0]
		out.append((name, float(t.effect[0]), float(t.sd[0][0]), low, high, float(t.pvalue)))
	return out

# create table with regression results
labels = {"Intercept": "Intercept (b0)", "arc_length": "Arc length (b1)", "SST2": "SST-2 vs MNLI (b2)", "arc_length:SST2": "Arc length x SST-2 (b3)"}
lines = ["# Arc-length regression"]
for name, result in fits.items():
	lines += ["", f"## {name}", "",
		  f"{int(result.nobs):,} observatioons", "",
		  "| Term | Coefficient | SE | 95% CI | p |", "| --- | --- | --- | --- | --- |"]
	ci = result.conf_int()
	for term, label in labels.items():
		lines.append(f"| {label} | {result.params[term]:+.3f} | {result.bse[term]:.3f} |"
			     f"[{ci.loc[term, 0]:+.3f}, {ci.loc[term, 1]:+.3f}] | {result.pvalues[term]:.3f} |")
	lines += ["", "| Slope | Estimate | SE | 95% CI | p |", 
		 "| --- | --- | --- | --- | --- |"]
	for label, est, se, low, high, p in slope_rows(result):
		lines.append(f"| {label} | {est:+.3f} | {se:.3f} | [{low:+.3f}, {high:+.3f}] | {p:.3f} |")

with open("results/arc_regression.md", "w") as f:
	f.write("\n".join(lines)+ "\n")

# per arc length summary stored as csv file
summary = []
for layer in focus_layers:
	for d in np.unique(arc):
		words = arc == d
		row = {"layer": layer, "arc_length": int(d), "n_words": int(words.sum())}
		for m in models:
			row[f"{m}_uas"] = round(100 * correct[m][layer][words].mean(), 2)
		for task in ["sst2", "mnli"]:
			row[f"{task}_decrease"] = round(row["pretrained_uas"] - row[f"{task}_uas"], 2)
		summary.append(row)
summary = pd.DataFrame(summary)
summary.to_csv("results/arc_regression_by_length.csv", index=False)

# plot of regression model results
shown = (summary[summary["n_words"] >= min_words_to_plot]
	 .groupby("arc_length", as_index=False)
	 .agg(n_words=("n_words", "first"), sst2_decrease=("sst2_decrease", "mean"), mnli_decrease=("mnli_decrease", "mean")))
result = fits["layers 9-12 pooled"]
xs = np.arange(1, int(shown["arc_length"].max()) + 1)
sizes = 12 + 60 * np.sqrt(shown["n_words"] / shown["n_words"].max())

fig, ax = plt.subplots(figsize=(6,3.8))
for task in ["sst2", "mnli"]:
	ax.scatter(shown["arc_length"], shown[f"{task}_decrease"], s=sizes, color=colours[task], marker=markers[task], alpha=0.8, label=task_names[task])
	line = np.mean([result.predict(pd.DataFrame({"arc_length":xs, 
		"SST2": int(task == "sst2"), "layer": layer}))  for layer in focus_layers], axis=0)
	ax.plot(xs, line, color=colours[task], linewidth=2)
ax.axhline(0, color="#888888", linewidth=0.8)
ax.set_xlabel("Arc length (words)")
ax.set_ylabel("Decrease in UAS vs pretrained")
ax.xaxis.set_major_locator(MaxNLocator(integer=True))
ax.spines[["top", "right"]].set_visible(False)
ax.grid(color="#e6e6e6", linewidth=0.6)
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig("figures/fig3_arc_regression.png", dpi=200)
plt.close(fig)

# print slopes
for name, result in fits.items():
	print(f"\n{name}:")
	for label, est, se, low, high, p in slope_rows(result):
		print(f" {label:<22} {est:+.3f} points/word 95% CI [{low:+.3f}, {high:+.3f}] p = {p:.3f}")
	print(f" {'Difference (b3)':<22} {result.params['arc_length:SST2']:+.3f}" 
	      f" p = {result.pvalues['arc_length:SST2']:.3f}")
print("\n Saved all outputs")
