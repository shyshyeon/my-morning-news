import os
import json
import re
import html
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
from google import genai
from google.genai import types

# 한국 시간(KST) 계산용 설정
KST = timezone(timedelta(hours=9))


def clean_text(raw_html: str) -> str:
    """기사 요약문에 섞인 HTML 태그와 특수문자를 깨끗한 글자로 바꿉니다."""
    if not raw_html:
        return ""
    text = html.unescape(raw_html)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def fetch_google_news(query: str, limit: int = 10) -> list[dict]:
    """구글 뉴스 한국어 RSS에서 최신 기사 후보를 가져옵니다."""
    encoded_query = urllib.parse.quote(query)
    url = f"https://news.google.com/rss/search?q={encoded_query}&hl=ko&gl=KR&ceid=KR:ko"

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0"}
    )
    with urllib.request.urlopen(req, timeout=15) as response:
        xml_data = response.read()

    root = ET.fromstring(xml_data)
    items = []

    for item in root.findall("./channel/item")[:limit]:
        title = clean_text(item.findtext("title", ""))
        link = item.findtext("link", "").strip()
        pub_date = item.findtext("pubDate", "").strip()
        description = clean_text(item.findtext("description", ""))
        source_el = item.find("source")
        source = clean_text(source_el.text) if source_el is not None else "뉴스"

        if title and link:
            items.append({
                "original_title": title,
                "source": source,
                "link": link,
                "pub_date": pub_date,
                "snippet": description[:300]
            })

    return items


def generate_easy_news_json(ai_candidates: list[dict], econ_candidates: list[dict]) -> dict:
    """제미나이 AI에게 뉴스 후보들을 보내고 초등학생 눈높이 해설 JSON을 받아옵니다."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY 환경변수가 설정되지 않았습니다!")

    client = genai.Client(api_key=api_key)

    prompt = f"""
너는 초등학생에게 세상 돌아가는 이야기를 아주 쉽고 재미있게 설명해 주는 친절한 선생님이야.
아래에 오늘 수집된 [AI·테크 뉴스 후보]와 [경제·증시 뉴스 후보]가 있어.

[미션]
1. [AI·테크 뉴스 후보]에서 서로 내용이 겹치지 않는 가장 중요하고 흥미로운 뉴스 딱 3개를 골라.
2. [경제·증시 뉴스 후보]에서도 서로 내용이 겹치지 않는 가장 중요하고 흥미로운 뉴스 딱 3개를 골라. (총 6개)
3. 고른 6개 뉴스 각각에 대해 아래 규칙에 맞춰 초등학생도 한 번에 이해할 수 있도록 쉽게 작성해 줘.

[각 뉴스 카드 작성 규칙]
- category: 반드시 "AI·테크" 또는 "경제·증시" 중 하나
- easy_title: 초등학생도 무슨 말인지 바로 알 수 있는 쉽고 흥미로운 제목 (1줄)
- summary_3lines: 핵심 내용을 초등학생 눈높이로 정리한 짧은 문장 3개 (문자열 3개짜리 리스트)
- why_important: 이 뉴스가 우리 생활이나 미래에 왜 중요한지 쉬운 비유를 들어 2~3문장으로 설명
- affected_sectors: 이 일로 영향을 받는 대표 기업이나 산업 이름과 그 이유 (예: "삼성전자, SK하이닉스 — AI에 들어가는 메모리 반도체 주문이 늘어날 수 있어요.")
- glossary: 기사에 나오는 어려운 경제·IT 용어 2~3개를 골라 초등학생에게 설명하듯 쉽게 풀이한 리스트 (각 항목은 {{"term": "용어", "meaning": "쉬운 뜻풀이"}} 형식)
- original_title: 원본 기사 제목
- source: 언론사 이름
- link: 원본 기사 링크 URL

[AI·테크 뉴스 후보]
{json.dumps(ai_candidates, ensure_ascii=False, indent=2)}

[경제·증시 뉴스 후보]
{json.dumps(econ_candidates, ensure_ascii=False, indent=2)}

반드시 아래 JSON 구조 그대로만 응답해:
{{
  "articles": [
    {{
      "category": "AI·테크",
      "easy_title": "...",
      "summary_3lines": ["첫째 줄", "둘째 줄", "셋째 줄"],
      "why_important": "...",
      "affected_sectors": "...",
      "glossary": [
        {{"term": "용어1", "meaning": "쉬운 설명1"}},
        {{"term": "용어2", "meaning": "쉬운 설명2"}}
      ],
      "original_title": "...",
      "source": "...",
      "link": "..."
    }}
  ]
}}
"""

    # 무료 티어에서 안정적으로 동작하는 최신 Flash 모델 순서대로 시도
    free_models = ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"]
    last_error = None

    for model_name in free_models:
        try:
            print(f"모델 {model_name} 호출 중...")
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.4,
                ),
            )
            raw_text = response.text.strip()
            raw_text = re.sub(r"^```json\s*", "", raw_text)
            raw_text = re.sub(r"\s*```$", "", raw_text)
            parsed = json.loads(raw_text)

            if "articles" in parsed and len(parsed["articles"]) > 0:
                print(f"성공! {model_name} 모델로 {len(parsed['articles'])}개 뉴스 정리 완료.")
                return parsed
        except Exception as e:
            print(f"{model_name} 시도 중 오류 발생: {e}")
            last_error = e

    raise RuntimeError(f"모든 무료 모델 호출에 실패했습니다. 마지막 오류: {last_error}")


def main():
    print("1. 최신 AI·테크 및 경제·증시 뉴스 후보 수집 시작...")
    ai_news = fetch_google_news("AI 인공지능 테크", limit=10)
    econ_news = fetch_google_news("경제 증시 주식", limit=10)
    print(f"수집 완료: AI·테크 {len(ai_news)}건, 경제·증시 {len(econ_news)}건")

    print("2. 제미나이 AI로 초등학생 눈높이 요약·해설 생성 중...")
    result = generate_easy_news_json(ai_news, econ_news)

    now_kst = datetime.now(KST)
    output_data = {
        "updated_at": now_kst.strftime("%Y년 %m월 %d일 %H:%M"),
        "articles": result["articles"]
    }

    with open("news.json", "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print("3. news.json 저장 완료!")


if __name__ == "__main__":
    main()
