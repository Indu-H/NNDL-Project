# Install packages if needed
# %pip install transformers datasets evaluate matplotlib --user
import warnings
warnings.filterwarnings("ignore")
import tensorflow as tf
tf.get_logger().setLevel('ERROR')
from datasets import load_dataset
from transformers import T5Tokenizer, T5ForConditionalGeneration, Seq2SeqTrainer, Seq2SeqTrainingArguments
import evaluate
import numpy as np
import matplotlib.pyplot as plt

# Use just 100 train and 20 validation/test samples (FAST)
train_data = load_dataset("cnn_dailymail", "3.0.0", split="train[:100]")
val_data = load_dataset("cnn_dailymail", "3.0.0", split="validation[:20]")
test_data = val_data  # Use same set for demo/report

tokenizer = T5Tokenizer.from_pretrained("t5-small")
model = T5ForConditionalGeneration.from_pretrained("t5-small")

def preprocess_function(examples):
    inputs = ["summarize: " + doc for doc in examples["article"]]
    model_inputs = tokenizer(inputs, max_length=512, padding="max_length", truncation=True)
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(examples["highlights"], max_length=150, padding="max_length", truncation=True)
    model_inputs["labels"] = [
        [(label if label != tokenizer.pad_token_id else -100) for label in labels_seq]
        for labels_seq in labels["input_ids"]
    ]
    return model_inputs

tokenized_train = train_data.map(preprocess_function, batched=True, remove_columns=train_data.column_names)
tokenized_val = val_data.map(preprocess_function, batched=True, remove_columns=val_data.column_names)

training_args = Seq2SeqTrainingArguments(
    output_dir="./fine_tuned_model",
    num_train_epochs=1,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    learning_rate=3e-4,
    weight_decay=0.01,
    save_total_limit=1,
    predict_with_generate=True,
    logging_dir="./logs",
    logging_steps=10,
    report_to=[],
)

rouge = evaluate.load("rouge")

def compute_metrics(eval_pred):
    preds, labels = eval_pred
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    results = rouge.compute(predictions=decoded_preds, references=decoded_labels, use_stemmer=True)
    # <--- FIX: Use as float always, never .mid
    return {k: float(v) * 100 for k, v in results.items()}

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

print("Starting fine-tuning...")
trainer.train()
print("Fine-tuning done.")

# Generate summaries for test samples
def generate_summary(text):
    inputs = tokenizer.encode("summarize: " + text, return_tensors="pt", max_length=512, truncation=True)
    summary_ids = model.generate(inputs, num_beams=4, max_length=150, early_stopping=True)
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)

generated = [generate_summary(sample["article"]) for sample in test_data]
references = [sample["highlights"] for sample in test_data]

results = rouge.compute(predictions=generated, references=references, use_stemmer=True)
results_percent = {key: float(value) * 100 for key, value in results.items()}

plt.figure(figsize=(8,5))
plt.bar([k.upper() for k in results_percent.keys()], results_percent.values(), color='royalblue')
plt.ylim(0, 100)
plt.ylabel("Score (%)")
plt.title("ROUGE Scores on CNN/DailyMail Validation")
plt.grid(axis='y', alpha=0.6, linestyle='--')
plt.show()

print("\nROUGE Scores:")
for k, v in results_percent.items():
    print(f"{k}: {v:.2f}%")

print("\n--- Sample Article (truncated) ---")
print(test_data[0]["article"][:600] + "...")

print("\n--- Reference Summary ---")
print(test_data[0]["highlights"])

print("\n--- Generated Summary ---")
gen_sum = generated[0]
print(gen_sum.capitalize() + ('.' if not gen_sum.endswith('.') else ''))
