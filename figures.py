import json
import os
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use("Agg")

models = ["pretrained", "sst2", "mnli"]
labels =  {"pretrained": "Pretrained", "sst2": "SST-2", "mnli": "MNLI"}

colors = {"pretrained": "tab:orange", "sst2": "tab:blue", "mnli":"lightseagreen"}
markers = {"pretrained": "o", "sst2": "x", "mnli": "^"}
marker_sizes = {"pretrained": 5, "sst2": 7, "mnli": 5}

main_layers = [9, 10, 11, 12]
arc_groups = ["1", "2-4", "5+"]

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({
	"font.size":11,
	"axes.spines.top": False,
	"axes.spines.right": False,
	"axes.grid": True,
	"grid.color": "#e6e6e6",
	"grid.linewidth": 0.6,
	"axes.edgecolor": "#888888",
	"axes.labelcolor": "#333333",
	"xtick.color": "#555555",
	"ytick.color": "#555555",
})

finetune = {}
for task in ["sst2", "mnli"]:
	with open(f"results/finetune_{task}.json") as f:
		finetune[task] = json.load(f)
probe = {}
for model in models:
	with open(f"results/probe_{model}.json") as f:
		probe[model] = sorted(json.load(f)["layers"], key=lambda r: r["layer"])

layers = [r["layer"] for r in probe["pretrained"]]

def series(model, getter):
	return [100 * getter(r) for r in probe[model]]

def uas(r):
	return r["real"]["test_acc_no_punct"]

def control(r):
	return r["control"]["test_acc_no_punct"]

def selectivity(r):
	return r["selectivity"]

def arc_uas(r, group):
	return r["real"]["test_acc_by_arc"][group]["acc"]

def shade_focus(ax):
	ax.axvspan(min(main_layers) - 0.5, max(main_layers) + 0.5, color= "#f2f2f2", zorder=0)

def label_line_ends(ax, values_by_model):
	ends = sorted(((values_by_model[model][-1], model) for model in models))
	ymin, ymax = ax.get_ylim()
	gap = 0.04 * (ymax - ymin)
	placed = []
	for y, m in ends:
		if placed and y - placed[-1] < gap:
			y = placed[-1] + gap
		placed.append(y)
		ax.annotate(labels[m], xy=(layers[-1], values_by_model[m][-1]), xytext=(layers[-1] + 0.35, y), textcoords="data", va="center", fontsize=9, color="#333333")

fig, ax = plt.subplots(figsize=(6.5, 3.8))
shade_focus(ax)
values = {model: series(model, uas) for model in models}
for model in models:
	ax.plot(layers, values[model], color=colors[model], marker=markers[model], markersize=marker_sizes[model], linewidth=2, label=labels[model])
ax.set_xticks(layers)
ax.set_xlim(-0.5, layers[-1] + 1.8)
ax.set_xlabel("Layer (0 = embeddings)")
ax.set_ylabel("UAS, EWT test")
label_line_ends(ax, values)
ax.legend(frameon=False, loc="lower right", fontsize=9)
fig.tight_layout()
fig.savefig("figures/fig1_uas_by_layer.png", dpi=200)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
for ax, getter, ylabel in [(axes[0], control, "Control accuracy (%)"), (axes[1], selectivity, "Selectivity (points)")]:
	shade_focus(ax)
	for model in models:
		ax.plot(layers, series(model, getter), color=colors[model], marker=markers[model], markersize=marker_sizes[model] - 1, linewidth=2, label=labels[model])
	ax.set_xticks(layers)
	ax.set_xlabel("Layer (0 = embeddings)")
	ax.set_ylabel(ylabel)
axes[1].axhline(0, color="#888888", linewidth=0.8)
axes[0].legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig("figures/fig2_control_selectivity.png", dpi=200)
plt.close(fig)

def mean_change(model, group):
	diffs = [arc_uas(probe[model][layer], group) - arc_uas(probe["pretrained"][layer], group) for layer in main_layers]
	return 100 * sum(diffs) / len(diffs)

fig, ax = plt.subplots(figsize=(6, 3.6))
width = 0.36
x = range(len(arc_groups))
for i, m in enumerate(["sst2", "mnli"]):
	changes = [mean_change(m, g) for g in arc_groups]
	positions = [xi + (i - 0.5) * (width + 0.02) for xi in x]
	bars = ax.bar(positions, changes, width=width, color=colors[m], label=labels[m], hatch=None if m == "sst2" else "//", edgecolor="white", linewidth=0.8)
	for bar, value in zip(bars, changes):
		ax.annotate(f"{value:+.1f}", xy=(bar.get_x() + bar.get_width() / 2, value), xytext=(0, 3 if value >= 0 else -10), textcoords="offset points", ha="center", fontsize=8, color="#333333")
ax.axhline(0, color="#555555", linewidth=0.8)
ax.margins(y=0.15)
ax.set_xticks(list(x))
ax.set_xticklabels([f"{g} word{'s' if g != '1' else ''}" for g in arc_groups])
ax.set_xlabel("Arc length (distance between word and head)")
ax.set_ylabel("Change in UAS vs pretrained (points)")
ax.grid(axis="x", visible=False)
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig("figures/fig3_uas_change_by_arc.png", dpi=200)
plt.close(fig)

lines = []

lines += ["## Table 1: Fine-tuning Accuracy", "", "| Model | Split | Accuracy (%) | Best epoch |", "| --- | --- | --- | --- |"]
for task in ["sst2", "mnli"]:
	r = finetune[task]
	best = max(r["dev_accuracy_by_epoch"], key=lambda e: e["dev_accuracy"])["epoch"]
	for split, acc in r["validation_accuracy"].items():
		lines.append(f"| {labels[task]} | {split} | {100 * acc:.1f} | {best} |")
lines += ["", "## Table 2: Probe results by layer (EWT test, punctuation excluded)", "", "| Layer |" + " | ".join(f"{labels[m]} UAS" for m in models) + " | " + " | ".join(f"{labels[m]} control" for m in models) 
	+ " | " + " | ".join(f"{labels[m]} selectivity" for m  in models) + " | ", "| --- |" + " --- |" * 9]
for layer in layers:
	cells = ([f"{100 * uas(probe[m][layer]):.1f}" for m in models]
	+ [f"{100 * control(probe[m][layer]):.1f}" for m in models]
	+ [f"{100 * selectivity(probe[m][layer]):+.1f}" for m in models])
	lines.append(f"| {layer} | " + " | ".join(cells) + " |")
lines += ["", "## Tables 3: UAS by arc length, layers 9-12 (EWT test, %)", "",
	"| Layer | Arc length | " + " | ".join(labels[m] for m in models)
	+ " | SST-2 change | MNLI change |", "| --- | --- |" + " --- |" * 5]
for layer in main_layers:
	for g in arc_groups:
		vals = {m: 100 * arc_uas(probe[m][layer], g) for m in models}
		lines.append(f"| {layer} | {g} |" + " | ".join(f"{vals[m]:.1f}" for m in models)
			+ f" | {vals['sst2'] - vals['pretrained']:+.1f}"
			+ f" | {vals['mnli'] - vals['pretrained']:+.1f} |")
n_words = {g: probe["pretrained"][0]["real"]["test_acc_by_arc"][g]["n_words"] for g in arc_groups}
lines += ["", "Test words per arc-length group: "
	+ ", ".join(f"{g}: {n_words[g]:,}" for g in arc_groups) + "."]
lines += ["", "## Table 4. Mean change in UAS from pretrained, layers 9-12 (points)", "", 
	"| Arc length | SST-2 | MNLI |", "| --- | --- | --- |"]
for g in arc_groups:
	lines.append(f"| {g} | {mean_change('sst2', g):+.1f} | {mean_change('mnli', g):+.1f} |")

with open("results/tables.md", "w") as f:
	f.write("\n".join(lines) + "\n")

print("Saved figures")
