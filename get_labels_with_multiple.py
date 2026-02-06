import pandas as pd
import json
import os
import glob
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI


# 1. OpenAI 클라이언트 설정 (환경변수나 별도 설정을 사용하세요)
client = OpenAI(api_key="YOUR_OPENAI_API_KEY")

# =========================================
# System Prompt (기존 그대로)
# =========================================
SYSTEM_PROMPT = """
당신은 대한민국 국회 회의록을 분석하는 정치 텍스트 분류 전문가입니다.

당신의 임무는 개별 "발언"이 논의의 실질적 내용에 해당하는지 여부를 이진 분류하는 것입니다.

라벨 정의는 다음과 같습니다.

- 0: 비실질적 발언
  - 인사말, 감사 표현, 의사진행 발언, 발언 순서/시간 안내, 착석·정회·속개 요청 등
  - 논의 내용(법안·정책·쟁점)에 직접적인 기여를 하지 않는 절차적/관용적 표현

- 1: 실질적 발언
  - 법안 또는 정책의 내용, 조항, 효과, 문제점, 개선안 등 구체적 논지를 포함한 발언
  - 찬성/반대 의견, 근거 제시, 데이터·사례 인용, 이해관계자 영향 평가 등

출력 형식 (JSON):
{
  "label": 0 또는 1,
  "label_name": "비실질적" 또는 "실질적",
  "reason": "간단한 한국어 설명"
}
"""

# =========================================
# Prompt 생성
# =========================================
def build_user_prompt(utterance: str) -> str:
    return f"""
다음 국회 회의록 발언이 실질적인 내용인지 비실질적인 내용인지 분류해 주세요.

[발언]
{utterance}

지정된 JSON 형식으로만 출력하세요.
"""

# =========================================
# GPT 요청 → JSON 파싱 함수
# =========================================
def classify_utterance_sync(utterance: str) -> dict:
    if not isinstance(utterance, str) or utterance.strip() == "":
        return {
            "label": 0,
            "label_name": "비실질적",
            "reason": "빈 발언 또는 공백 발언이므로 비실질적으로 처리합니다."
        }

    user_prompt = build_user_prompt(utterance)

    try:
        response = client.responses.create(
            model="gpt-4.1-mini",
            input=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            max_output_tokens=150
        )
    except Exception as e:
        return {
            "label": None,
            "label_name": None,
            "reason": f"API 호출 에러: {repr(e)}"
        }

    # 1순위: output_text
    raw_text = None
    if hasattr(response, "output_text") and response.output_text:
        raw_text = response.output_text[0]
    else:
        # 백업
        try:
            raw_text = response.output[0].content[0].text
        except Exception as e:
            return {
                "label": None,
                "label_name": None,
                "reason": f"응답 파싱 실패: {repr(e)}"
            }

    try:
        return json.loads(raw_text)
    except:
        return {
            "label": None,
            "label_name": None,
            "reason": f"JSON 파싱 실패: {raw_text}"
        }

# =========================================
# ThreadPoolExecutor 작업 단위
# =========================================
def process_row(index: int, text: str) -> tuple:
    result = classify_utterance_sync(text)
    return index, result

# =========================================
# 단일 파일 처리 함수
# =========================================
def process_excel_file(filepath: str, output_dir: str):
    print(f"\n▶ 처리 시작: {filepath}")

    try:
        df = pd.read_excel(filepath, sheet_name=1)
    except Exception as e:
        print(f"❌ 엑셀 파일 로딩 실패: {filepath} | {repr(e)}")
        return

    TEXT_COL = "발언내용1"

    if TEXT_COL not in df.columns:
        print(f"❌ 컬럼 '{TEXT_COL}'을 찾을 수 없음: {filepath}")
        return

    total = len(df)
    print(f" - 총 {total}개 발언 처리")

    labels = [None] * total
    label_names = [None] * total
    reasons = [None] * total

    # 병렬 처리
    max_workers = 5
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for idx, row in df.iterrows():
            text = row[TEXT_COL]
            futures.append(executor.submit(process_row, idx, text))

        for i, fut in enumerate(as_completed(futures), start=1):
            index, result = fut.result()
            labels[index] = result.get("label")
            label_names[index] = result.get("label_name")
            reasons[index] = result.get("reason")

            if i % 50 == 0 or i == total:
                print(f"   {i}/{total} 라벨링 완료")

    df["label"] = labels
    df["label_name"] = label_names
    df["label_reason"] = reasons

    # 출력 파일 이름 생성
    base_name = os.path.basename(filepath).replace(".xlsx", "")
    output_path = os.path.join(output_dir, f"{base_name}_labeled.csv")

    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"✔ 저장 완료: {output_path}")

# =========================================
# 폴더 내 모든 xlsx 파일 처리 실행
# =========================================
def process_folder(input_folder: str, output_folder: str):

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    file_list = glob.glob(os.path.join(input_folder, "*.xlsx"))

    print(f"\n=== 총 {len(file_list)}개 XLSX 파일 발견 ===")

    for filepath in file_list:
        process_excel_file(filepath, output_folder)

    print("\n=== 모든 파일 처리 완료 ===")

# =========================================
# 실행 예시
# =========================================
if __name__ == "__main__":
    input_folder = "/home/bighillanal/dw/paper(NLI)/data"     # 분석할 xlsx 폴더
    output_folder = "/home/bighillanal/dw/paper(NLI)/labeled"  # 결과 저장 폴더

    process_folder(input_folder, output_folder)