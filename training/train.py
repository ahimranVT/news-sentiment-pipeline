import torch
import evaluate
import numpy as np
from datasets import load_dataset
from transformers import DistilBertTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer

output_dir = "models/sentiment"

dataset = load_dataset('glue', 'sst2')
dataset = dataset.rename_column('label', 'labels')

# Loading the tokenizer
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

def tokenize(batch):
    return tokenizer(
            batch['sentence'],
            padding='max_length',
            truncation=True,
            max_length=128, 
        )

tokenized = dataset.map(tokenize, batched=True)
tokenized.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

tokenized['train'] = tokenized['train'].select(range(2000))
tokenized['validation'] = tokenized['validation'].select(range(200))

# Loading the classifier
model = AutoModelForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2)

training_args = TrainingArguments(
    eval_strategy='epoch',
    save_strategy='epoch',
    learning_rate=2e-5,
    per_device_train_batch_size=32,
    num_train_epochs=3,
    output_dir=output_dir,
    load_best_model_at_end=True,
    logging_strategy='epoch'
)

# Setting up evaluation
metric = evaluate.load('accuracy')

def compute_metrics(eval_preds):
    logits, labels = eval_preds
    predictions = np.argmax(logits, axis=-1)
    return metric.compute(predictions=predictions, references=labels)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized['train'],
    eval_dataset=tokenized['validation'],
    compute_metrics=compute_metrics,
)

trainer.train()

trainer.save_model()