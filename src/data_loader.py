from datasets import load_dataset
from transformers import BertTokenizer
from torch.utils.data import DataLoader
import torch

from .config import MODEL_NAME, MAX_LENGTH, TRAIN_SUBSET_SIZE, VAL_SUBSET_SIZE, BATCH_SIZE


class SST2Dataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def load_sst2_data():
    dataset = load_dataset("glue", "sst2")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

    train_data = dataset["train"].select(range(TRAIN_SUBSET_SIZE))
    val_size = min(VAL_SUBSET_SIZE, len(dataset["validation"]))
    val_data = dataset["validation"].select(range(val_size))

    train_sentences = list(train_data["sentence"])
    train_labels = list(train_data["label"])

    val_sentences = list(val_data["sentence"])
    val_labels = list(val_data["label"])

    train_encodings = tokenizer(
        train_sentences,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH
    )

    val_encodings = tokenizer(
        val_sentences,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH
    )

    train_dataset = SST2Dataset(train_encodings, train_labels)
    val_dataset = SST2Dataset(val_encodings, val_labels)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    return tokenizer, train_loader, val_loader