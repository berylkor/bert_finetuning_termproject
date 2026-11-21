"""
extract_hidden_layer.py

run on a GPU once per model
load the model and prepared EWT sentences
run the sentences through the model in batches
then keep each word's first word-piece vector for every layer
save the word-piece vector 

Output
	- data/hidden/<model>
"""
import argparse
import json
import os
os.environ.setdefault("HF_HOME", f"/scratch/{os.environ['USER']}/hf_cache")
import numpy as np
from transformers import AutoModel, AutoTokenizer
import torch

tokenizer_name = "bert-base-uncased"

# paths to all models
model_paths = {
	"pretrained": "bert-base-uncased",
	"sst2": "checkpoints/sst2/final",
	"mnli": "checkpoints/mnli/final",
}

# path to prepared ewt sentences
ewt_dir = "data/processed/ewt"
splits = ["train", "dev", "test"]
# no of sentences per batch
batch_size = 32

parser = argparse.ArgumentParser(description="Extract BERT hidden states")
parser.add_argument("--model", required=True, choices=list(model_paths))
args = parser.parse_args()

# path to extracted hidden layers
out_dir = f"data/hidden/{args.model}"
os.makedirs(out_dir, exist_ok=True)
# set device gpu if available or fall back on cpu
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Model: {args.model} ({model_paths[args.model]}), device: {device}")

# load the model
tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
model = AutoModel.from_pretrained(model_paths[args.model]).to(device)
model.eval()
# store the number of layers
no_layers = model.config.num_hidden_layers + 1
# store the hidden size
hidden_size = model.config.hidden_size

for split in splits:
	# load the prepared sentences
	with open(os.path.join(ewt_dir, f"{split}.jsonl"), encoding="utf-8") as f:
		sentences = [json.loads(line) for line in f]
	# store the number of words in a sentence in a split
	no_words = sum(len(s["words"]) for s in sentences)
	out_path = os.path.join(out_dir, f"{split}.npy")
	hidden = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16, shape=(no_layers, no_words, hidden_size))
	# run the sentences through the model in batches
	# create counter to track where the next sentence's vectors in the output array will be written
	word_position = 0
	for start in range(0, len(sentences), batch_size):
		batch = sentences[start:start + batch_size]
		inputs = tokenizer.pad({"input_ids": [s["input_ids"] for s in batch]}, return_tensors="pt").to(device)
		# forward pass
		with torch.no_grad():
			outputs = model(**inputs, output_hidden_states=True)
		layers = torch.stack(outputs.hidden_states)
		for b, sent in enumerate(batch):
			positions = torch.tensor(sent["first_subword"], device=device)
			word_vectors = layers[:, b, positions, :]
			n = len(sent["words"])
			hidden[:, word_position:word_position + n, : ] = word_vectors.half().cpu().numpy()
			word_position += n
	hidden.flush()
	assert word_position == no_words, "word count mismatch"
	print(f"{split:>5}: {len(sentences)} sentences, {no_words} words -> {out_path} {tuple(hidden.shape)}")
print("Done")


















