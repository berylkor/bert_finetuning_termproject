"""
prep_data.py

Run this after load_data.py
Holds out a dev set from the training data SST-2 and MNLI
Shrinks MNLI to the same size as SST-2
Tokenizes with the BERT tokenizer
Saves the prepared data

Output

        data/processed/sst2
        data/processed/mnli
"""

from datasets import DatasetDict, load_from_disk
from transformers import AutoTokenizer

# name of model whose tokenizer will be used
model_name = "bert-base-uncased"
# maximum input length in word-pieces
max_length = 128
# random seed to be used for each random choice
seed = 42
# set up a dictionary to store the  tokenized datasets
tasks = {
        "sst2": {
                "text": ("sentence", None), # SST-2 data is a single sentence
                "eval_splits": ["validation"], # dataset validation splits
		"dev_fraction": 0.05, # fraction of dataset to hold out
	},
	"mnli": {
		"text": ("premise", "hypothesis"), # MNLI is made of a pair
		"eval_splits": ["validation_matched", "validation_mismatched"],
		"dev_fraction": 0.01, # fraction of dataset to holdout
	}
}

# load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)

# initialize a variable to store the SST-2 size which will be used to shrink MNLI
n_train = None

for task, cfg in tasks.items():
	print(f"\n=== {task} ===")
	# load raw datasets
	data = load_from_disk(f"data/{task}")
	# store each text column
	first_text_col, second_text_col = cfg["text"]
	# retrieve label names
	label_names = data["train"].features["label"].names

	# hold out dev set from datasets
	split = data["train"].train_test_split(
		test_size=cfg["dev_fraction"], seed=seed, stratify_by_column="label"
	)
	ds = DatasetDict({"train": split["train"], "dev": split["test"]})
	# add in validation splits from dataset	
	for name in cfg["eval_splits"]:
		ds[name] = data[name]
	# subsample MNLI to match SST-2 sample size
	if task == "sst2":
		# store size of SST-2
		n_train = ds["train"].num_rows
	elif task == "mnli":
		# store full size of MNLI
		full_size = ds["train"].num_rows
		# subsample MNLI using stratified sampling to maintain label balance
		ds["train"] = ds["train"].train_test_split(train_size=n_train, seed=seed, stratify_by_column="label")["train"]
		print(f"MNLI subsampled from {full_size} to {ds['train'].num_rows} to match SST-2")

	def tokenize(batch):
		# tokenize datasets into word-piece IDs for BERT model
		first = batch[first_text_col]
		second = batch[second_text_col] if second_text_col else None
		encode = tokenizer(first, second, truncation=True, max_length=max_length)
		encode["n_tokens"] = [len(ids) for  ids in tokenizer(first, second)["input_ids"]]
		return encode

	ds = ds.map(tokenize, batched=True)

	for name, d in ds.items():
		counts ={label_names[i]: d["label"].count(i) for i in range(len(label_names))}
		n_trunc = sum(n > max_length for n in d["n_tokens"])
		print(f"{name:>22}: {d.num_rows:>7} rows | labels {counts} | {n_trunc} truncated ({100 * n_trunc / d.num_rows:.2f}%)")

	# decode an example
	example = ds["train"][0]
	print("example input:", tokenizer.decode(example["input_ids"]))
	print("example label:", label_names[example["label"]])

	# saved processed dataset
	ds.save_to_disk(f"data/processed/{task}")
	print(f"saved to data/processed/{task}")
