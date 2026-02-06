import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

# 1) 데이터 로드
df = pd.read_csv("/home/bighillanal/dw/paper(NLI)/data/comment.csv")

# 2) 사용할 라벨 컬럼 이름 지정
#   - 실제 파일에서 컬럼명이 'label'이면 아래처럼 바꿔주세요.
label_col = "label"   # 예: label_col = "label"

# 3) 결측치 제거 (위원회, label1 둘 다 있어야 층화 가능)
df = df.dropna(subset=["위원회", label_col])

# 4) 층 정보 생성: "위원회 + label1" 조합을 하나의 클래스처럼 사용
strata = df["위원회"].astype(str) + "||" + df[label_col].astype(str)

# 5) 층화 추출 설정: 전체에서 500개를 층화 샘플링
N_SAMPLE = 500
splitter = StratifiedShuffleSplit(
    n_splits=1,
    test_size=N_SAMPLE,  # 정수로 넣으면 '테스트셋 개수' 의미
    random_state=42
)

# 6) 인덱스 뽑기
for _, eval_idx in splitter.split(df, strata):
    eval_df = df.iloc[eval_idx].copy()

# 7) 결과 저장
eval_df.to_csv("/home/bighillanal/dw/paper(NLI)/data/comment_eval_500.csv", index=False)
print(eval_df["위원회"].value_counts())
print(eval_df[label_col].value_counts())

eval_df.to_excel("/home/bighillanal/dw/paper(NLI)/data/comment.xlsx", index=False)

