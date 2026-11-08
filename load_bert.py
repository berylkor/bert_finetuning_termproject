"""
load_bert.py

Download pretrained BERT and tokenizer
Load and run on sample sentence
Save model version info

Output
	model and tokenizer files
	model_info.json
	
"""

import json
import os
from datetime import datetime, timezone

os.environ.setdefault("HF_HOME", f"/scratch/{os.environ['USER']}/hf_cache")

from huggingface_hub import HfApi
from transformers import AutoModel, AutoTokenizer
import torch

#  store model name
model_name = "bert-base-uncased"

# initialize variable to store model version
revision = None

# show where the cache is saved to
print(f"Saving the Hugging Face cache: {os.environ['HF_HOME']}")

# set the revision variable to the version to be downloaded
if revision is None:
	commit_id = revision or HfApi().model_info(model_name).sha
print(f"\nModel: {model_name}\nVersion: {commit_id}")

# store downloaded tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
print(f"\nTokenizer downloaded: vocabulary of {tokenizer.vocab_size} word pieces")

# download pretrained BERT
model = AutoModel.from_pretrained(model_name, revision=revision)
n_params = sum(p.numel() for p in model.parameters())
print(f"Model downloaded: {model.config.num_hidden_layers} layers, hidden size {model.config.hidden_size}, {n_params / 1e6:.1f}M parameters")

# run test on sample sentence
sentence = "The keys are on the cabinet"
inputs = tokenizer(sentence, return_tensors="pt")

model.eval()
with torch.no_grad():
	# store the state of each hidden layer
	outputs = model(**inputs, output_hidden_states=True)

hidden_states = outputs.hidden_states
print(f"\n Test sentence: {sentence}")
print(f"Word-pieces: {tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])}")
print(f"Hidden states returned: {len(hidden_states)} (embeddings and {len(hidden_states) - 1} layers)")
print(f"Shape of each {tuple(hidden_states[0].shape)}")

assert len(hidden_states) == model.config.num_hidden_layers + 1, "unexpected number of layers"

# store model info in a dictionary
info = {
	"model_name": model_name,
	"revision": commit_id,
	"num_layers": model.config.num_hidden_layers,
	"hidden_size": model.config.hidden_size,
	"num_parameters": n_params,
	"vocab_size": tokenizer.vocab_size,
	"date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}

# write model info to a json file
with open("model_info.json", "w") as f:
	json.dump(info, f, indent=2)

print("\n Saved version info to model_info.json")

