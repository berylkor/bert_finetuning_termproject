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

with open("results/tables.md", "w") as f:
	f.write("\n".join(lines) + "\n")

print("Saved figures")
