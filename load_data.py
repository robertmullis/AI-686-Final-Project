from datasets import load_dataset

train_dataset = load_dataset("pengyizhou/accented_english", split="train")
valid_dataset = load_dataset("pengyizhou/accented_english", split="valid")
test_dataset  = load_dataset("pengyizhou/accented_english", split="test")

train_dataset.save_to_disk("data/train")
valid_dataset.save_to_disk("data/valid")
test_dataset.save_to_disk("data/test")
