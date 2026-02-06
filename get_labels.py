import pandas as pd
import json
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed

# 1. OpenAI 클라이언트 설정
# OpenAI API 설정 (환경변수나 별도 설정을 사용하세요)
client = OpenAI(api_key="YOUR_OPENAI_API_KEY")

SYSTEM_PROMPT = """
당신은 대한민국 국회 회의록을 분석하는 정치 텍스트 분류 전문가입니다.

당신의 임무는 개별 "발언"이 논의의 실질적 내용에 해당하는지 여부를 이진 분류하는 것입니다.

라벨 정의는 다음과 같습니다.

- 0: 비실질적 발언
  - 인사말, 감사 표현, 의사진행 발언, 발언 순서/시간 안내, 착석·정회·속개 요청 등
  - 논의 내용(법안·정책·쟁점)에 직접적인 기여를 하지 않는 절차적/관용적 표현
  - 예시:
    - "위원장님, 고생 많으십니다."
    - "잠시 정회를 요청합니다."
    - "이상으로 제 발언을 마치겠습니다."
    - "다음 발언자께서는 답변해 주시기 바랍니다."

- 1: 실질적 발언
  - 법안 또는 정책의 내용, 조항, 효과, 문제점, 개선안 등 구체적 논지를 포함한 발언
  - 찬성/반대 의견, 근거 제시, 데이터·사례 인용, 이해관계자 영향 평가 등
  - 예시:
    - "이 법안의 제5조는 시장의 자율성을 심각하게 침해합니다."
    - "이 개정안은 사회적 합의를 무시하고 일방적으로 추진되고 있습니다."
    - "데이터에 따르면, 해당 정책은 예산 낭비 외에는 효과가 없습니다."
    - "이 법안에 대한 재검토와 수정 발의가 필요합니다."

판단 원칙:
- 발언에 실질적 논지(법안/정책/쟁점에 대한 평가, 근거, 제안)가 하나라도 포함되어 있으면 1(실질적)로 분류합니다.
- 단순한 인사, 절차 안내, 발언 시작/종료 멘트, 질의 요청 형식의 관용구는 0(비실질적)으로 분류합니다.
- 애매한 경우에는 보수적으로 판단하여, "실질적 정책·법안 내용에 대한 언급이 없으면" 0(비실질적)로 분류합니다.

출력 형식:
- 반드시 아래 JSON 형식만 출력하세요 (여분 텍스트 금지):
  {
    "label": 0 또는 1,
    "label_name": "비실질적" 또는 "실질적",
    "reason": "간단한 한국어 설명 (한두 문장)"
  }
"""

def build_user_prompt(utterance: str) -> str:
    return f"""다음 국회 회의록 발언이 실질적인 내용인지 비실질적인 내용인지 분류해 주세요.

[발언]
{utterance}

위 발언에 대해 위에서 정의한 기준에 따라 0 또는 1 라벨을 부여한 뒤, 지정된 JSON 형식으로만 출력하세요.
"""

def classify_utterance_sync(utterance: str) -> dict:
    """
    한 개 발언을 GPT로 분류하고, 결과 JSON(dict)을 반환.
    ThreadPool에서 호출하는 동기 버전.
    """
    if not isinstance(utterance, str) or utterance.strip() == "":
        # 빈/공백 발언은 비실질적으로 처리
        return {
            "label": 0,
            "label_name": "비실질적",
            "reason": "빈 발언 또는 공백 발언이므로 비실질적으로 처리합니다."
        }

    user_prompt = build_user_prompt(utterance)

    response = client.responses.create(
        model="gpt-4.1-mini",
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.0,
        max_output_tokens=150,
    )

    raw_text = response.output[0].content[0].text

    try:
        result = json.loads(raw_text)
    except json.JSONDecodeError:
        # JSON 형식이 깨진 경우 최소한의 정보만 남기기
        result = {
            "label": None,
            "label_name": None,
            "reason": f"JSON 파싱 실패: {raw_text}"
        }

    return result

def process_row(index: int, text: str) -> tuple:
    """
    쓰레드에서 실행될 작업 단위 함수.
    index: 원본 DataFrame 인덱스
    text: 발언 내용1
    """
    result = classify_utterance_sync(text)
    return index, result

def main():
    # ==========================
    # 1) 엑셀 2번째 시트 읽기
    # ==========================
    INPUT_EXCEL = "/home/bighillanal/dw/paper(NLI)/data/상세검색_국회회의록_발언목록_2025-12-01_환경.xlsx"

    # sheet_name=1 -> 엑셀에서 "두 번째 탭"
    df = pd.read_excel(INPUT_EXCEL, sheet_name=1)

    # 텍스트가 들어있는 컬럼명
    TEXT_COL = "발언내용1"   # 질문에서 주신 그대로 사용

    total = len(df)
    print(f"총 행 수: {total}")

    # 결과 placeholder
    labels = [None] * total
    label_names = [None] * total
    reasons = [None] * total

    # ==========================
    # 2) ThreadPoolExecutor로 병렬 분류
    # ==========================
    max_workers = 5  # API 상황 보고 조정 가능

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []

        for idx, row in df.iterrows():
            text = row.get(TEXT_COL, "")
            fut = executor.submit(process_row, idx, text)
            futures.append(fut)

        for i, fut in enumerate(as_completed(futures), start=1):
            index, result = fut.result()

            labels[index] = result.get("label")
            label_names[index] = result.get("label_name")
            reasons[index] = result.get("reason")

            if i % 50 == 0 or i == total:
                print(f"[{i}/{total}] 라벨링 완료 (쓰레드 병렬 처리 중)")

    # ==========================
    # 3) 결과를 DF에 붙이고 CSV로 저장
    # ==========================
    df["label"] = labels
    df["label_name"] = label_names
    df["label_reason"] = reasons

    OUTPUT_CSV = "/home/bighillanal/dw/paper(NLI)/data/상세검색_국회회의록_발언목록_2025-12-01_환경_labeled.csv"
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    print(f"라벨링 완료: {OUTPUT_CSV} 저장됨")

if __name__ == "__main__":
    main()
