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

ewt_dir = "data/processed/test"
splits = ["train", "dev", "test"]
tasks = ["real", "control"]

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
