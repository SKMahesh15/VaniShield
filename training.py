import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
import evaluate

data_files = {"train": "Hing_labelled_data_cleaned.csv"}
raw_datasets = load_dataset("csv", data_files=data_files)

split_datasets = raw_datasets["train"].train_test_split(test_size=0.2, seed=42)
train_ds = split_datasets["train"]
eval_ds = split_datasets["test"]

print("Sample row:", train_ds[0])

model_name = "Hate-speech-CNERG/indic-abusive-allInOne-MuRIL"

tokenizer = AutoTokenizer.from_pretrained(model_name)


def tokenize_function(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=128,
    )


train_enc = train_ds.map(tokenize_function, batched=True)
eval_enc = eval_ds.map(tokenize_function, batched=True)

train_enc = train_enc.remove_columns(["text"])
eval_enc = eval_enc.remove_columns(["text"])

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2,
)

accuracy = evaluate.load("accuracy")
f1 = evaluate.load("f1")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy.compute(predictions=preds, references=labels)
    f1_score = f1.compute(predictions=preds, references=labels, average="weighted")
    return {"accuracy": acc["accuracy"], "f1": f1_score["f1"]}


training_args = TrainingArguments(
    output_dir="./vanishield-badwords-model",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,
    num_train_epochs=3,
    fp16=True,
    logging_steps=50,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_enc,
    eval_dataset=eval_enc,
    compute_metrics=compute_metrics,
)

trainer.train()

save_dir = "./vanishield-badwords-finetuned"
trainer.save_model(save_dir)
tokenizer.save_pretrained(save_dir)

print(f"Model saved to {save_dir}")
