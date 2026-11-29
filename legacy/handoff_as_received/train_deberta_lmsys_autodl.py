import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import inspect
import numpy as np
import pandas as pd
import torch

from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)


# =========================
# 0. Basic settings
# =========================

DATA_PATH = "/root/autodl-tmp/lmsys_chat_50k_qwen_token_lengths.csv"

MODEL_NAME = "microsoft/deberta-v3-base"

OUTPUT_DIR = "/root/autodl-tmp/lmsys_deberta_length_classifier_formal"

RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("WARNING: No GPU detected. Training will be very slow.")


# =========================
# 1. Load data
# =========================

df = pd.read_csv(DATA_PATH)

data = df[["query", "response", "input_len", "output_len"]].copy()

data = data.dropna(subset=["query", "response", "input_len", "output_len"])
data = data[
    (data["input_len"] > 0) &
    (data["output_len"] > 0)
].reset_index(drop=True)

print("Dataset shape:", data.shape)


# =========================
# 2. Train / validation / test split
# =========================
# 70% train, 10% validation, 20% test

train_val_df, test_df = train_test_split(
    data,
    test_size=0.2,
    random_state=RANDOM_SEED,
    shuffle=True
)

train_df, val_df = train_test_split(
    train_val_df,
    test_size=0.125,
    random_state=RANDOM_SEED,
    shuffle=True
)

print("Train shape:", train_df.shape)
print("Validation shape:", val_df.shape)
print("Test shape:", test_df.shape)


# =========================
# 3. Construct short/long labels
# =========================
# Use only training data to define the threshold

length_threshold = train_df["output_len"].quantile(0.7)

print("Output length threshold:", length_threshold)

train_df = train_df.copy()
val_df = val_df.copy()
test_df = test_df.copy()

train_df["L_star"] = (train_df["output_len"] > length_threshold).astype(int)
val_df["L_star"] = (val_df["output_len"] > length_threshold).astype(int)
test_df["L_star"] = (test_df["output_len"] > length_threshold).astype(int)

print("Train long ratio:", train_df["L_star"].mean())
print("Validation long ratio:", val_df["L_star"].mean())
print("Test long ratio:", test_df["L_star"].mean())


# Save split files for reproducibility
train_df.to_csv(
    "/root/autodl-tmp/lmsys_train_split_deberta.csv",
    index=False,
    encoding="utf-8-sig"
)

val_df.to_csv(
    "/root/autodl-tmp/lmsys_val_split_deberta.csv",
    index=False,
    encoding="utf-8-sig"
)

test_df.to_csv(
    "/root/autodl-tmp/lmsys_test_split_deberta.csv",
    index=False,
    encoding="utf-8-sig"
)


# =========================
# 4. Prepare HuggingFace datasets
# =========================

print("Loading tokenizer and model...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    use_fast=False
)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

print("Model loaded.")


def make_hf_dataset(input_df):
    tmp = input_df[["query", "L_star"]].copy()
    tmp = tmp.rename(columns={"L_star": "labels"})
    return Dataset.from_pandas(tmp.reset_index(drop=True))


train_dataset = make_hf_dataset(train_df)
val_dataset = make_hf_dataset(val_df)
test_dataset = make_hf_dataset(test_df)


def tokenize_function(batch):
    return tokenizer(
        batch["query"],
        padding="max_length",
        truncation=True,
        max_length=256
    )


print("Tokenizing datasets...")

train_dataset = train_dataset.map(tokenize_function, batched=True)
val_dataset = val_dataset.map(tokenize_function, batched=True)
test_dataset = test_dataset.map(tokenize_function, batched=True)

train_dataset = train_dataset.remove_columns(["query"])
val_dataset = val_dataset.remove_columns(["query"])
test_dataset = test_dataset.remove_columns(["query"])

train_dataset.set_format("torch")
val_dataset.set_format("torch")
test_dataset.set_format("torch")


# =========================
# 5. Metrics
# =========================

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)

    return {
        "accuracy": accuracy_score(labels, preds),
        "precision_long": precision_score(labels, preds, zero_division=0),
        "recall_long": recall_score(labels, preds, zero_division=0),
        "f1_long": f1_score(labels, preds, zero_division=0),
    }


def evaluate_label_prediction(y_true, y_pred, name):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    true_short = y_true == 0
    true_long = y_true == 1

    epsilon_SL = np.mean(y_pred[true_short] == 1)
    epsilon_LS = np.mean(y_pred[true_long] == 0)

    return {
        "predictor": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_long": precision_score(y_true, y_pred, zero_division=0),
        "recall_long": recall_score(y_true, y_pred, zero_division=0),
        "f1_long": f1_score(y_true, y_pred, zero_division=0),
        "epsilon_SL_short_to_long": epsilon_SL,
        "epsilon_LS_long_to_short": epsilon_LS,
        "true_long_ratio": np.mean(y_true),
        "pred_long_ratio": np.mean(y_pred)
    }


# =========================
# 6. TrainingArguments
# =========================

sig_args = inspect.signature(TrainingArguments.__init__).parameters

common_kwargs = dict(
    output_dir=OUTPUT_DIR,
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_steps=100,
    load_best_model_at_end=True,
    metric_for_best_model="f1_long",
    greater_is_better=True,
    report_to="none",
    fp16=torch.cuda.is_available(),
    save_total_limit=2
)

if "evaluation_strategy" in sig_args:
    common_kwargs["evaluation_strategy"] = "epoch"
elif "eval_strategy" in sig_args:
    common_kwargs["eval_strategy"] = "epoch"

if "save_strategy" in sig_args:
    common_kwargs["save_strategy"] = "epoch"

training_args = TrainingArguments(**common_kwargs)


# =========================
# 7. Trainer
# =========================

sig_trainer = inspect.signature(Trainer.__init__).parameters

trainer_kwargs = dict(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics
)

if "tokenizer" in sig_trainer:
    trainer_kwargs["tokenizer"] = tokenizer
elif "processing_class" in sig_trainer:
    trainer_kwargs["processing_class"] = tokenizer

trainer = Trainer(**trainer_kwargs)


# =========================
# 8. Train
# =========================

print("Start training...")

trainer.train()

print("Training finished.")


# =========================
# 9. Predict on validation set
# =========================

print("Predicting validation set...")

val_pred_output = trainer.predict(val_dataset)

val_logits = val_pred_output.predictions
val_labels = val_pred_output.label_ids

val_probs = torch.softmax(torch.tensor(val_logits), dim=1).numpy()
val_long_prob = val_probs[:, 1]

target_long_ratio = train_df["L_star"].mean()


# =========================
# 10. Calibrated threshold
# =========================
# Match predicted long ratio to true train long ratio

deberta_calib_threshold = np.quantile(
    val_long_prob,
    1 - target_long_ratio
)

print("DeBERTa calibrated threshold:", deberta_calib_threshold)
print("Target long ratio:", target_long_ratio)


# =========================
# 11. Accuracy-optimized threshold
# =========================
# Select threshold on validation set only

candidate_thresholds = np.linspace(0.1, 0.9, 161)

best_acc = -1
best_acc_threshold = 0.5

for th in candidate_thresholds:
    val_pred = (val_long_prob >= th).astype(int)
    acc = accuracy_score(val_labels, val_pred)

    if acc > best_acc:
        best_acc = acc
        best_acc_threshold = th

print("DeBERTa accuracy-optimized threshold:", best_acc_threshold)
print("Validation best accuracy:", best_acc)


# =========================
# 12. Evaluate on test set
# =========================

print("Predicting test set...")

test_pred_output = trainer.predict(test_dataset)

test_logits = test_pred_output.predictions
test_labels = test_pred_output.label_ids

test_probs = torch.softmax(torch.tensor(test_logits), dim=1).numpy()
test_long_prob = test_probs[:, 1]

test_result_df = test_df.copy()

test_result_df["deberta_long_prob"] = test_long_prob

# Default threshold
test_result_df["L_hat_deberta_default"] = (
    test_long_prob >= 0.5
).astype(int)

# Calibrated threshold
test_result_df["L_hat_deberta_calib"] = (
    test_long_prob >= deberta_calib_threshold
).astype(int)

# Accuracy-optimized threshold
test_result_df["L_hat_deberta_acc_opt"] = (
    test_long_prob >= best_acc_threshold
).astype(int)


deberta_results = []

deberta_results.append(
    evaluate_label_prediction(
        test_result_df["L_star"],
        test_result_df["L_hat_deberta_default"],
        "DeBERTa default threshold"
    )
)

deberta_results.append(
    evaluate_label_prediction(
        test_result_df["L_star"],
        test_result_df["L_hat_deberta_calib"],
        "DeBERTa calibrated threshold"
    )
)

deberta_results.append(
    evaluate_label_prediction(
        test_result_df["L_star"],
        test_result_df["L_hat_deberta_acc_opt"],
        "DeBERTa accuracy-optimized threshold"
    )
)

deberta_results_df = pd.DataFrame(deberta_results)

print(deberta_results_df)


# =========================
# 13. Save results
# =========================

test_result_df.to_csv(
    "/root/autodl-tmp/lmsys_deberta_label_predictions_formal.csv",
    index=False,
    encoding="utf-8-sig"
)

deberta_results_df.to_csv(
    "/root/autodl-tmp/lmsys_deberta_predictor_results_formal.csv",
    index=False,
    encoding="utf-8-sig"
)

threshold_info = pd.DataFrame([{
    "length_threshold": length_threshold,
    "deberta_calib_threshold": deberta_calib_threshold,
    "deberta_accuracy_optimized_threshold": best_acc_threshold,
    "validation_best_accuracy": best_acc,
    "target_long_ratio": target_long_ratio
}])

threshold_info.to_csv(
    "/root/autodl-tmp/lmsys_deberta_threshold_info.csv",
    index=False,
    encoding="utf-8-sig"
)

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("Saved:")
print("/root/autodl-tmp/lmsys_deberta_label_predictions_formal.csv")
print("/root/autodl-tmp/lmsys_deberta_predictor_results_formal.csv")
print("/root/autodl-tmp/lmsys_deberta_threshold_info.csv")
print(OUTPUT_DIR)