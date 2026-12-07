"""
train_linear_probes.py

"""
import argparse
import json
import os
from datetime import datetime, timezone
import numpy as np
import torch
import torch.nn as nn

# variables for model settings
learning_rate = 1e-3
batch_size = 32
max_epochs = 30
patience = 3
seed = 42

ewt_dir = "data/processed/ewt"
splits = ["train", "dev", "test"]
tasks = ["real", "control"]

# the arc length grouped as short, medium and long arc
arc_buckets = [("1", 1, 1), ("2-4", 2, 4), ("5+", 5, 10**6)]

parser = argparse.ArgumentParser(description="Train dependency probes")
parser.add_argument("--model", required=True, choices=["pretrained", "sst2", "mnli"])
parser.add_argument("--smoke_test", action="store_true", help="tiny run (2 layers, 1 epoch, few sentences) to check the script works")
args = parser.parse_args()
# set number of epochs to 1 for smoke test
if args.smoke_test:
	max_epochs = 1
# set to GPU if avaialable
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Model: {args.model}, device: {device}")

data = {}
for split in splits:
	# read the split jsonl file
	with open(os.path.join(ewt_dir, f"{split}.jsonl"), encoding="utf-8") as f:
		sentences = [json.loads(line) for line in f]
	lengths = [len(s["words"]) for s in sentences]
	starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
	# set up a small run to test
	if args.smoke_test:
		sentences, lengths, starts = sentences[:200], lengths[:200], starts[:200]
	data[split] = {
		"sentences": sentences,
		"lengths": lengths,
		"starts": starts,
		"hidden": np.load(f"data/hidden/{args.model}/{split}.npy", mmap_mode="r"),
	}
	print(f"{split:>5}: {len(sentences)} sentences")
n_layers, _, hidden_size = data["train"]["hidden"].shape
layers = [0, n_layers - 1] if args.smoke_test else list(range(n_layers))

def make_batches(split, layer_vectors, task, shuffle, generator=None):
	"""
		yields padded batches for one split
	Arguments: 
		split - current split being worked on
		layer_vectors - weigth vector for the current layer being probes
		task - current task (SST-2 or MNLI)
		shuffle - whether or not the word order should be shuffled
	Output:
		vectors - word vectors for the layer
		targets - head positions
		mask - set to True for actual words and False for padding
		punct - set to True for punctuation
	"""
	d = data[split]
	order = np.arange(len(d["sentences"]))
	if shuffle:
		order = order[torch.randperm(len(order), generator=generator).numpy()]
	for i in range(0, len(order), batch_size):
		idx = order[i:i + batch_size]
		max_n = max(d["lengths"][k] for k in idx)
		vectors = torch.zeros(len(idx), max_n, hidden_size, device=device)
		targets = torch.full((len(idx), max_n), -100, dtype=torch.long, device=device)
		mask = torch.zeros(len(idx), max_n, dtype=torch.bool, device=device)
		punct = torch.zeros(len(idx), max_n, dtype=torch.bool, device=device)
		arc = torch.zeros(len(idx), max_n, dtype=torch.long, device=device)
		for b, k in enumerate(idx):
			n, s = d["lengths"][k], d["starts"][k]
			sent = d["sentences"][k]
			vectors[b, :n] = layer_vectors[s:s+n].float()
			targets[b, :n] = torch.tensor(sent[f"{task}_heads"], device=device)
			mask[b, :n] = True
			punct[b, :n] = torch.tensor([u == "PUNCT" for u in sent["upos"]], device=device)
			arc[b, :n] = torch.tensor([abs(i-h) for i,h in enumerate(sent["real_heads"])], device=device)
		yield vectors, targets, mask, punct, arc

class BilinearProbe(nn.Module):
	def __init__(self, size):
		super().__init__()
		self.W = nn.Linear(size, size, bias=False)
	def forward(self, vectors, mask):
		scores = self.W(vectors) @ vectors.transpose(1, 2)
		return scores.masked_fill(~mask.unsqueeze(1), float("-inf"))

def evaluate(probe, split, layer_vectors, task):
	"""
		Calculate the accuracy of head predictions 
		using all words, and excluding punctuation
	"""
	probe.eval()
	correct = total = correct_np = total_np = 0
	by_arc = {name: {"correct": 0, "total": 0} for name, _, _ in arc_buckets}
	with torch.no_grad():
		for vectors, targets, mask, punct, arc in make_batches(split, layer_vectors, task, shuffle=False):
			predictions = probe(vectors, mask).argmax(dim=-1)
			right = (predictions == targets) & mask
			correct += right.sum().item()
			total += mask.sum().item()
			no_punct  = mask & ~punct
			correct_np += (right & no_punct).sum().item()
			total_np += no_punct.sum().item()
			for name, shortest, longest in arc_buckets:
				in_group = no_punct & (arc >= shortest) & (arc <= longest)
				by_arc[name]["correct"] += (right & in_group).sum().item()
				by_arc[name]["total"] += in_group.sum().item()
	acc_by_arc = {
		name: {"acc": c["correct"] / c["total"] if c["total"] else None, "n_words": c["total"]}
		for name, c in by_arc.items()
	}
	return {"acc": correct / total, "acc_no_punct": correct_np / total_np, "acc_by_arc": acc_by_arc}

def train_probe(layer_vectors, task):
	"""
		main function that trains the linear probes
	"""
	torch.manual_seed(seed)
	generator = torch.Generator().manual_seed(seed)
	probe = BilinearProbe(hidden_size).to(device)
	optimizer = torch.optim.Adam(probe.parameters(), lr=learning_rate)
	loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
	
	best_dev, best_state, best_epoch, bad_epochs = -1.0, None, 0, 0

	for epoch in range(1, max_epochs + 1):
		probe.train()
		for vectors, targets, mask, _, _ in make_batches("train", layer_vectors["train"], task, shuffle=True, generator=generator):
			scores = probe(vectors, mask)
			loss = loss_fn(scores.reshape(-1, scores.size(-1)), targets.reshape(-1))
			optimizer.zero_grad()
			loss.backward()
			optimizer.step()
		dev = evaluate(probe, "dev", layer_vectors["dev"], task)["acc_no_punct"]
		if dev > best_dev:
			best_dev, best_epoch, bad_epochs = dev, epoch, 0
			best_state = {k:v.detach().clone() for k, v in probe.state_dict().items()}
		else:
			bad_epochs += 1
			if bad_epochs >= patience:
				break
	probe.load_state_dict(best_state)
	return probe, best_dev, best_epoch

results = []
for layer in layers:
	layer_vectors = {
		split: torch.from_numpy(np.array(data[split]["hidden"][layer])).to(device) for split in splits
	}
	row = {"layer": layer}
	for task in tasks:
		probe, best_dev, best_epoch = train_probe(layer_vectors, task)
		test = evaluate(probe, "test", layer_vectors["test"], task)
		row[task] = {
			"dev_acc_no_punct": best_dev,
			"test_acc": test["acc"],
			"test_acc_no_punct": test["acc_no_punct"],
			"test_acc_by_arc": test["acc_by_arc"],
			"best_epoch": best_epoch,
		}
	# calculate selectivity to assess how the probe does on rwal syntax compared to the memorisable random heads
	row["selectivity"] = row["real"]["test_acc_no_punct"] - row["control"]["test_acc_no_punct"]
	results.append(row)
	by_arc = " ".join(f"{name}: {v['acc']:.4f}" for name, v in row["real"]["test_acc_by_arc"].items() if v["acc"] is not None)
	print(f"layer {layer:>2}: UAS {row['real']['test_acc_no_punct']:.4f} | control {row['control']['test_acc_no_punct']:.4f} | selectivity {row['selectivity']:.4f} | UAS by arc length {by_arc}")
	del layer_vectors
	if device == "cuda":
		torch.cuda.empty_cache()

output = {
	"model": args.model,
	"smoke_test": args.smoke_test,	
	"settings": {
		"probe": "bilinear, score(i, j) = h_i^T W h_j",
		"word_vector": "first word-piece",
		"learning_rate": learning_rate,
		"batch_size": batch_size,
		"max_epochs": max_epochs,
		"patience": patience,
		"seed": seed,
	},
	"layers": results,
	"finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}	
path = f"results/probe_{args.model}" + ("_smoke" if args.smoke_test else "") + ".json"
with open(path, "w") as f:
	json.dump(output, f, indent=2)
print(f"Results saved to {path}")
