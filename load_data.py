from datasets import load_dataset, load_from_disk

# Load sst-2 and mnli datasets
sst2 = load_dataset("nyu-mll/glue", "sst2")
mnli = load_dataset("nyu-mll/glue", "mnli")

# print dataset summaries
print("SST-2:", sst2)
print("MNLI:", mnli)

# print the first row
print("SST-2 Training Example:", sst2["train"][0])
print("MNLI Training Example:", mnli["train"][0])

# check data labels
print("SST-2 Labels:", sst2["train"].features["label"])
print("SST-2 label counts:", sst2["train"].to_pandas()["label"].value_counts())

print("MNLI Labels:", mnli["train"].features["label"])
print("MNLI label counts:", mnli["train"].to_pandas()["label"].value_counts())

sst2.save_to_disk("data/sst2")
mnli.save_to_disk("data/mnli")

