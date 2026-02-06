import os
from click import clear
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

import torch
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

# =========================
# 1. 설정값
# =========================

# 학습에 사용할 CSV 파일 경로
DATA_PATH = "/home/bighillanal/dw/paper(NLI)/data/comment.csv"   # 또는 "merged_labeled_all.csv" 등으로 변경

TEXT_COL = "발언내용1"       # 발언 텍스트 컬럼명
LABEL_COL = "label"          # 라벨 컬럼명 (0/1)

# 사용할 한국어 사전학습 모델 (원하는 걸로 교체 가능)
# 예시1: KoELECTRA-small
MODEL_NAME = "monologg/koelectra-small-v3-discriminator"
# 예시2: KLUE-BERT-base 사용 시:
# MODEL_NAME = "klue/bert-base"

# 결과 출력/로그 디렉토리
OUTPUT_DIR = "/home/bighillanal/dw/paper(NLI)/model"


# =========================
# 2. 데이터 불러오기 및 전처리
# =========================

df = pd.read_csv(DATA_PATH)

# 필요시 결측값 제거
df = df.dropna(subset=[TEXT_COL, LABEL_COL])

# 라벨을 int로 보장 (0/1)
df[LABEL_COL] = df[LABEL_COL].astype(int)

print("데이터 샘플:")
print(df[[TEXT_COL, LABEL_COL]].head())

# =========================
# 3. Train / Validation / Test 분할
# =========================

# 먼저 train+temp / test 분할 (예: test 10%)
train_temp_df, test_df = train_test_split(
    df,
    test_size=0.1,
    stratify=df[LABEL_COL],
    random_state=42,
)

train_df, val_df = train_test_split(
    train_temp_df,
    test_size=0.1,
    stratify=train_temp_df[LABEL_COL],
    random_state=42,
)

print(f"Train size: {len(train_df)}")
print(f"Validation size: {len(val_df)}")
print(f"Test size: {len(test_df)}")

# HuggingFace Dataset으로 변환
train_ds = Dataset.from_pandas(train_df.reset_index(drop=True))
val_ds = Dataset.from_pandas(val_df.reset_index(drop=True))
test_ds = Dataset.from_pandas(test_df.reset_index(drop=True))

dataset = DatasetDict({
    "train": train_ds,
    "validation": val_ds,
    "test": test_ds,
})


# =========================
# 4. 토크나이저 및 인코딩 함수 정의
# =========================

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_function(examples):
    return tokenizer(
        examples[TEXT_COL],
        padding="max_length",
        truncation=True,
        max_length=256,
    )

tokenized_datasets = dataset.map(tokenize_function, batched=True)

# Trainer가 사용하지 않을 컬럼 정리
tokenized_datasets = tokenized_datasets.remove_columns(
    [TEXT_COL] + [col for col in tokenized_datasets["train"].column_names if col.startswith("__")]
)

# label 컬럼명은 그대로 "label"이어야 함
tokenized_datasets = tokenized_datasets.rename_column(LABEL_COL, "labels")
tokenized_datasets.set_format("torch")


# =========================
# 5. 모델 로드 (이진 분류)
# =========================

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

# GPU 사용 여부 출력
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print("Using device:", device)


# =========================
# 6. 평가 메트릭 함수
# =========================

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)

    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", zero_division=0
    )

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# =========================
# 7. TrainingArguments & Trainer 설정
# =========================

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    evaluation_strategy="epoch",      # 매 epoch 끝날 때마다 validation
    save_strategy="epoch",            # 매 epoch checkpoint 저장
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=3,               # 필요에 따라 3~5 조정
    weight_decay=0.01,
    logging_dir=os.path.join(OUTPUT_DIR, "logs"),
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    save_total_limit=3,               # 체크포인트 최대 3개만 보관
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)


# =========================
# 8. 학습 실행
# =========================

trainer.train()

# =========================
# 9. 테스트셋 평가
# =========================

print("===== Test set evaluation =====")
test_results = trainer.evaluate(tokenized_datasets["test"])
print(test_results)

# =========================
# 10. 최종 모델 저장
# =========================

FINAL_MODEL_DIR = os.path.join(OUTPUT_DIR, "final_model")
trainer.save_model(FINAL_MODEL_DIR)
tokenizer.save_pretrained(FINAL_MODEL_DIR)

print("최종 모델 저장 경로:", FINAL_MODEL_DIR)
