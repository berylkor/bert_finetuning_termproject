"""
  	finetune a copy of BERT on each task
"""
import argparse
import json
import math
import os
from datetime import datetime, timezone

os.environ.setdefault("HF_HOME", f"/scratch/{os.environ['USER']}/hf_cache")

import numpy as np
from datasets import load_from_disk
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments, set_seed,)
import torch

# variable to store the model name
model_name = "bert-base-uncased" 

# hyperparameters
learning_rate = 0.00002
batch_size = 32
num_epochs = 3
warmup_fraction = 0.1
weight_decay = 0.01
seed = 42

# task information 
tasks = {
	"sst2": {"num_labels": 2, "eval_splits": ["validation"]},
	"mnli": {"num_labels": 3, "eval_splits": ["validation_matched", "validation_mismatched"]},
}

# command line options to determine which task to run and whether or not to do a quick test
parser = argparse.ArgumentParser(description="Fine-tune BERT on SST-2 or MNLI")
parser.add_argument("--task", required=True, choices=list(tasks))
parser.add_argument("--smoke_test", action="store_true", help="a small run to check if the script runs")
args = parser.parse_args()

# set task from command line input
task = args.task
# set task settings from tasks dictionary
cfg = tasks[task]
# set folder for run's checkpoint and final model. Set a separate folder for smoke test
out_dir = f"checkpoints/{task}" + ("_smoke" if args.smoke_test else "")
# set random seed for runs 
set_seed(seed)

print(f"=== Fine-tuning {model_name} on {task} ===")
print(f"GPU available:  {torch.cuda.is_available()}" + (f"running on GPU" if torch.cuda.is_available() else " Warning: running on CPU "))

# load processed tokenized data
ds = load_from_disk(f"data/processed/{task}")
label_names = ds["train"].features["label"].names

model_columns = ["input_ids", "token_type_ids", "attention_mask", "label"]
ds = ds.remove_columns([c for c in ds["train"].column_names if c not in model_columns])

# for smoke test reduce the size of every split
if args.smoke_test:
	for name in ds:
		ds[name] = ds[name].select(range(min(256, ds[name].num_rows)))
	num_epochs = 1

for name, d in ds.items():
	print(f"{name:>22}: {d.num_rows} examples")

# load pretrained BERT
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(
	model_name, 
	num_labels=cfg["num_labels"], 
	id2label=dict(enumerate(label_names)), 
	label2id={name: i for i, name in enumerate(label_names)},
)

data_collator = DataCollatorWithPadding(tokenizer)

def compute_metrics(eval_pred):
	"""
	the function takes in the model's scores and returns the computed accuracy
	args:
		eval_pred - model's logits and true labels
	return:
		dictionary with computed accuracy
	"""
	logits, labels = eval_pred
	predictions = np.argmax(logits, axis=-1)
	return {"accuracy": float((predictions == labels).mean())}

# training settings
steps_per_epoch = math.ceil(ds["train"].num_rows / batch_size)
total_steps = steps_per_epoch * num_epochs
warmup_steps = int(warmup_fraction * total_steps)

training_args = TrainingArguments(
	output_dir=out_dir,
	learning_rate=learning_rate,
	per_device_train_batch_size=batch_size,
	per_device_eval_batch_size=64,
	num_train_epochs=num_epochs,
	warmup_steps=warmup_steps,
	lr_scheduler_type="linear",
	weight_decay=weight_decay,
	seed=seed,
	eval_strategy="epoch",
	save_strategy="epoch",
	load_best_model_at_end=True,
	metric_for_best_model="accuracy",
	save_total_limit=1,
	logging_steps=100,
	fp16=torch.cuda.is_available(),
	report_to="none",
)


trainer = Trainer(
	model=model,
	args=training_args,
	train_dataset=ds["train"],
	eval_dataset=ds["dev"],
	data_collator=data_collator,
	processing_class=tokenizer,
	compute_metrics=compute_metrics,
)

print(f"Training: {num_epochs} epochs x {steps_per_epoch} updates/epoch = {total_steps} updates ({warmup_steps} warmup)")

# train BERT
train_result = trainer.train()

# store dev accuracy after each epoch
dev_by_epoch = [
	{"epoch": round(e["epoch"]), "dev_accuracy": e["eval_accuracy"]}
	for e in trainer.state.log_history if "eval_accuracy" in e
]
print("\nDev accuracy by epoch:")
for e in dev_by_epoch:
	print(f"epoch {e['epoch']}: {e['dev_accuracy']:.4f}")
print(f"Best checkpoint: {trainer.state.best_model_checkpoint}")

# evaluate accuracte on the validation sets from the orginal datasets
validation_accuracy = []
for name in cfg["eval_splits"]:
	metrics = trainer.evaluate(ds[name], metric_key_prefix=name)
	validation_accuracy[name] = metrics[f"{name}_accuracy"]
	print(f"{name} accuracy: {validation_accuracy[name]:.4f}")

# save the final model
final_dir = f"{out_dir/final}"
trainer.save_model(final_dir)
print(f"\nModel saved to {final_dir}")

# save finetuning results
results = {
	"task": task,
	"model_name": model_name,
	"smoke_test": args.smoke_test,
	"settings": {
		"learning_rate": learning_rate,
		"batch_size": batch_size,
		"num_epochs": num_epochs,
		"warmup_steps": warmup_steps,
		"total_steps": total_steps,
		"weight_decay": weight_decay,
		"seed": seed,
		"train_examples": ds["train"].num_rows,
	},
	"dev_accuracy_by_epoch": dev_by_epoch,
	"best_checkpoint": trainer.state.best_model_checkpoint,
	"validation_accuracy": validation_accuracy,
	"train_runtime_seconds": round(train_result.metrics["train_runtime"]),
	"gpu": "yes" if torch.cuda.is_available() else "cpu",
	"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}

os.makedirs("results", exist_ok=True)
results_path = f"results/finetune_{task}" + ("_smoke" if args.smoke_test else "") + ".json"
# write results to a json
with open(results_path, "w") as f:
	json.dump(results, f, indent=2)
print(f"Results saved to {results_path}")
