import argparse, json
from pathlib import Path
import numpy as np
from seqeval.metrics import precision_score, recall_score, f1_score, classification_report
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForTokenClassification, DataCollatorForTokenClassification, Trainer, TrainingArguments
from car_insurance_sba.models.gbert import LABELS, LABEL2ID, ID2LABEL

p = argparse.ArgumentParser(description="Fine-tune pretrained German BERT for token-level claim field extraction.")
p.add_argument("--train-jsonl", required=True)
p.add_argument("--validation-jsonl", required=True)
p.add_argument("--test-jsonl", required=True)
p.add_argument("--model-name-or-path", default="deepset/gbert-base")
p.add_argument("--output", default="models/checkpoints/gbert_claim_ner")
p.add_argument("--epochs", type=float, default=3)
p.add_argument("--batch-size", type=int, default=4)
p.add_argument("--learning-rate", type=float, default=2e-5)
a = p.parse_args()

def load_jsonl(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    for i, row in enumerate(rows):
        if len(row.get("tokens", [])) != len(row.get("tags", [])):
            raise ValueError(f"tokens/tags length mismatch in {path}, line {i+1}")
        unknown = set(row["tags"]) - set(LABEL2ID)
        if unknown: raise ValueError(f"Unknown BIO tags in {path}, line {i+1}: {unknown}")
    return Dataset.from_list(rows)

tokenizer = AutoTokenizer.from_pretrained(a.model_name_or_path)

def align(batch):
    enc = tokenizer(batch["tokens"], is_split_into_words=True, truncation=True, max_length=192)
    labels = []
    for i, tags in enumerate(batch["tags"]):
        word_ids = enc.word_ids(batch_index=i)
        prev = None; row_labels = []
        for wid in word_ids:
            if wid is None: row_labels.append(-100)
            elif wid != prev: row_labels.append(LABEL2ID[tags[wid]])
            else: row_labels.append(-100)
            prev = wid
        labels.append(row_labels)
    enc["labels"] = labels
    return enc

train_ds = load_jsonl(a.train_jsonl).map(align, batched=True)
val_ds = load_jsonl(a.validation_jsonl).map(align, batched=True)
test_ds = load_jsonl(a.test_jsonl).map(align, batched=True)
model = AutoModelForTokenClassification.from_pretrained(a.model_name_or_path, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID)
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    true_predictions=[]; true_labels=[]
    for pred_row, label_row in zip(predictions, labels):
        pred_tags=[]; true_tags=[]
        for pred_id, label_id in zip(pred_row, label_row):
            if int(label_id) == -100: continue
            pred_tags.append(ID2LABEL[int(pred_id)])
            true_tags.append(ID2LABEL[int(label_id)])
        true_predictions.append(pred_tags); true_labels.append(true_tags)
    return {"entity_precision": precision_score(true_labels,true_predictions), "entity_recall": recall_score(true_labels,true_predictions), "entity_f1": f1_score(true_labels,true_predictions)}

args = TrainingArguments(output_dir=a.output, learning_rate=a.learning_rate, num_train_epochs=a.epochs, per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=a.batch_size, eval_strategy="epoch", save_strategy="epoch", logging_strategy="steps", logging_steps=25, load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False, report_to="none")
trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds, data_collator=DataCollatorForTokenClassification(tokenizer), processing_class=tokenizer, compute_metrics=compute_metrics)
trainer.train()
print("Held-out test loss/metrics:", trainer.evaluate(test_ds))
trainer.save_model(a.output); tokenizer.save_pretrained(a.output)
print("Saved GBERT token-classification model:", a.output)
print("Use entity-level precision/recall/F1 above. The synthetic seed corpus is too small for generalisation claims.")
