import os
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
# 1. 공통 설정
# =========================

DATA_PATH = "/home/bighillanal/dw/paper(NLI)/data/comment.csv"      # 학습용 CSV
TEXT_COL = "발언내용1"
LABEL_COL = "label"

OUTPUT_ROOT = "/home/bighillanal/dw/paper(NLI)/model"  # 모델별 결과 저장 루트 디렉토리

# 비교할 모델 목록 (HuggingFace 이름, 보고서에 쓸 이름)
MODEL_CONFIGS = [
    ("monologg/koelectra-small-v3-discriminator", "KoELECTRA-small"),
    ("snunlp/KR-ELECTRA-discriminator",           "KR-ELECTRA-small"),
    ("beomi/KcELECTRA-base-v2022",                           "KoBERT"),
    ("bert-base-multilingual-cased",              "mBERT"),
]


# =========================
# 2. 데이터 로드 & 분리 (한 번만!)
# =========================

df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=[TEXT_COL, LABEL_COL])
df[LABEL_COL] = df[LABEL_COL].astype(int)

print("데이터 샘플:")
print(df[[TEXT_COL, LABEL_COL]].head())

# Train-temp / Test (10%)
train_temp_df, test_df = train_test_split(
    df,
    test_size=0.1,
    stratify=df[LABEL_COL],
    random_state=42,
)

# Train / Validation (train_temp의 10% → 전체의 약 9%)
train_df, val_df = train_test_split(
    train_temp_df,
    test_size=0.1,
    stratify=train_temp_df[LABEL_COL],
    random_state=42,
)

print(f"Train size: {len(train_df)}")
print(f"Validation size: {len(val_df)}")
print(f"Test size: {len(test_df)}")

# 공통 raw Dataset (토크나이저는 모델마다 다르므로 나중에 map 다시 돌림)
raw_dataset = DatasetDict({
    "train": Dataset.from_pandas(train_df.reset_index(drop=True)),
    "validation": Dataset.from_pandas(val_df.reset_index(drop=True)),
    "test": Dataset.from_pandas(test_df.reset_index(drop=True)),
})


# =========================
# 3. 평가 메트릭 함수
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


device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# 모델별 결과를 저장할 리스트
results = []


# =========================
# 4. 모델별로 반복 파인튜닝 & 평가
# =========================

for model_name, display_name in MODEL_CONFIGS:
    print("\n" + "="*60)
    print(f"▶ 모델 학습 시작: {display_name} ({model_name})")
    print("="*60)

    # 4-1) 토크나이저 로드 및 토크나이징
    if "kobert" in model_name.lower():
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize_function(examples):
        return tokenizer(
            examples[TEXT_COL],
            padding="max_length",
            truncation=True,
            max_length=256,
        )

    tokenized_datasets = raw_dataset.map(tokenize_function, batched=True)

    # 사용하지 않을 컬럼 제거 (__index__ 등)
    remove_cols = [TEXT_COL]
    remove_cols += [col for col in tokenized_datasets["train"].column_names if col.startswith("__")]

    tokenized_datasets = tokenized_datasets.remove_columns(remove_cols)

    # label 컬럼 이름 통일
    tokenized_datasets = tokenized_datasets.rename_column(LABEL_COL, "labels")
    tokenized_datasets.set_format("torch")

    # 4-2) 분류 모델 로드
    if "kobert" in model_name.lower():
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=2,
            trust_remote_code=True
        ).to(device)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=2,
        ).to(device)

    # 4-3) TrainingArguments 설정
    output_dir = os.path.join(OUTPUT_ROOT, display_name.replace(" ", "_"))
    training_args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=3,    # 필요시 3~5로 조정
        weight_decay=0.01,
        logging_dir=os.path.join(output_dir, "logs"),
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        save_total_limit=2,
    )

    # 4-4) Trainer 생성
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    # 4-5) 학습
    trainer.train()

    # 4-6) 테스트셋 평가
    test_metrics = trainer.evaluate(tokenized_datasets["test"], metric_key_prefix="test")
    # test_metrics: {'test_loss': ..., 'test_accuracy': ..., 'test_precision': ..., 'test_recall': ..., 'test_f1': ...}

    # 필요한 값만 추려서 results에 저장
    results.append({
        "모델": display_name,
        "Accuracy": test_metrics.get("test_accuracy"),
        "Precision": test_metrics.get("test_precision"),
        "Recall": test_metrics.get("test_recall"),
        "F1-score": test_metrics.get("test_f1"),
    })

    print(f"▶ {display_name} Test 결과:", test_metrics)

# =========================
# 5. 결과 표 생성
# =========================

results_df = pd.DataFrame(results)
# 소수점 4자리 정도로 보기 좋게
results_df[["Accuracy", "Precision", "Recall", "F1-score"]] = \
    results_df[["Accuracy", "Precision", "Recall", "F1-score"]].round(4)

print("\n\n================ 최종 비교 결과 ================")
print(results_df.to_string(index=False))

# 필요하면 CSV로 저장
results_df.to_csv(os.path.join(OUTPUT_ROOT, "model_comparison.csv"), index=False, encoding="utf-8-sig")
print("\n비교 결과 저장:", os.path.join(OUTPUT_ROOT, "model_comparison.csv"))
