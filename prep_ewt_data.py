"""
prep_ewt_data.py

Reads the .conllu files
Tokenize sentences 
Build the control  task
Build the probe targets for both tasks 
Save processed data

Output
	- data/processed/ewt
"""
import json
import os
import random
os.environ.setdefault("HF_HOME", f"/scratch/{os.environ['USER']}/hf_cache")
from transformers import AutoTokenizer

# model name as used in all files
model_name = "bert-base-uncased"

# directory with ewt files
ewt_dir = "data"

# output directory for processed ewt data
out_dir = "data/processed/ewt"
# data splits
splits = ["train", "dev", "test"]
# set random seed
seed = 42

bert_max_length = 512

control_behaviors = ["self", "first", "last"]

# read the .conllu files while skipping lines with empty nodes and multi-word tokens
def read_conllu(path):
	sentences = []
	words, upos, heads = [], [], []
	with open(path, encoding="utf-8") as f:
		for line in f:
			# strip based on new line
			line = line.rstrip("\n")
			if not line:
				# append word pieces
				if words:
					sentences.append({"words": words, "upos": upos, "heads": heads})
				words, upos, heads = [], [], []
				continue
			# skip if it is a comment line
			if line.startswith("#"):
				continue
			cols = line.split("\t")
			# skip if multi-word token or empty
			if "-" in cols[0] or "." in cols[0]:
				continue
			# append word pieces
			words.append(cols[1])
			upos.append(cols[3])
			heads.append(int(cols[6]))
		if words:
			sentences.append({"words": words, "upos": upos, "heads":heads})
		return sentences

data = {}
# loop over splits
for split in splits:
	# get file path for each split
	path = os.path.join(ewt_dir, f"en_ewt-ud-{split}.conllu")
	# read file using function
	data[split] = read_conllu(path)
	print(f"{split:>5}: {len(data[split])} sentences read from {path}")

tokenizer = AutoTokenizer.from_pretrained(model_name)

for split in splits:
	kept = []
	for sent in data[split]:
		batch = tokenizer(sent["words"], is_split_into_words=True)
		first_subword = {}
		for position, word_index in enumerate(batch.word_ids()):
			if word_index is not None and word_index not in first_subword:
				first_subword[word_index] = position
		# skip sentence that are longer than BERT can handle
		if len(batch["input_ids"]) > bert_max_length or len(first_subword) != len(sent["words"]):
			continue
		sent["input_ids"] = batch["input_ids"]
		sent["first_subword"] = [first_subword[i] for i in range(len(sent["words"]))]
		kept.append(sent)
	# count sentences skipped
	skipped = len(data[split]) - len(kept)
	data[split] = kept
	if skipped:
		print(f"{split:>5}: skipped {skipped} sentences")

# control task
all = sorted({w.lower() for split in splits for s in data[split] for w in s["words"]})
rng = random.Random(seed)
behavior_of_type = {t: rng.choice(control_behaviors) for t in all}

# set the probe targets
for split in splits:
	for sent in data[split]:
		n = len(sent["words"])
		# convert the heads from treebank
		sent["real_heads"] = [i if h == 0 else h - 1 for i, h in enumerate(sent["heads"])]
		control = []
		for i, w in enumerate(sent["words"]):
			# find and store current  word behavior
			behavior = behavior_of_type[w.lower()]
			# assign the number based on the behavior
			control.append(i if behavior == "self" else 0 if behavior == "first" else n - 1)
			# save the control target
			sent["control_heads"] = control
			# delete the old heads
			del sent["heads"]

# save the statistics
# create directory for storing results
os.makedirs(out_dir, exist_ok=True)
for split in splits:
	path = os.path.join(out_dir, f"{split}.jsonl")
	with open(path, "w", encoding="utf-8") as f:
		for sent in data[split]:
			f.write(json.dumps(sent, ensure_ascii=False) + "\n")
	# counts the number of words in the split
	no_words = sum(len(s["words"]) for s in data[split])
	# counts the number of punctions in the split
	no_punctuation = sum(u == "PUNCT" for s in data[split] for u in s["upos"])
	print(f"{split:>5}: {len(data[split])} sentences, {no_words} words ({no_punctuation} punctions) -> {path}")

counts = {b: list(behavior_of_type.vales()).count(b) for b in control_behaviors}
print(f"\nControl task: {len(all)} word types; behaviors {counts}")
example = data["dev"][0]
print("\nExample (dev sentence):")
for i, w in enumerate(example["words"]):
	head = example["real_heads"][i]
	print(f"{w:<12} real head: {example['words'][head]: <12} control head: {example['words'][example['control_heads'][i]]}")
