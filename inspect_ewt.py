file_path = "data/en_ewt-ud-train.conllu"

with open(file_path, "r", encoding="utf-8") as file:
	for _ in range(30):
		line = file.readline()
		if not line:
			break
		print(line, end="")
