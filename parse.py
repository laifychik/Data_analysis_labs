import requests
import time
import logging
import xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd

BASE_URL = "http://export.arxiv.org/api/query"

SEARCH_QUERY = (
    'cat:astro-ph* AND '
    'submittedDate:[202605010000 TO 202605312359]'
)

TARGET_PAPERS = 500
BATCH_SIZE = 100
SLEEP_BETWEEN_REQUESTS = 3
MAX_RETRIES = 3
RETRY_DELAY = 10

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_CSV = DATA_DIR / "arxiv_astroph_papers.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}

def fetch_batch(start: int, max_results: int = BATCH_SIZE) -> str | None:
    params = {
        "search_query": SEARCH_QUERY,
        "start": start,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "ascending",  # для стабильности пагинации
    }

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            logger.info(f"Запрос: start={start}, max_results={max_results} (попытка {attempt})")
            response = requests.get(BASE_URL, params=params, timeout=30)
            response.raise_for_status()
            return response.text
        except requests.RequestException as e:
            logger.warning(f"Ошибка запроса: {e}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY)
            else:
                logger.error("Исчерпаны попытки. Пропускаем батч.")
                return None

def parse_entry(entry: ET.Element) -> dict:
    def _text(tag: str) -> str:
        el = entry.find(tag, ATOM_NS)
        return el.text.strip() if el is not None and el.text else ""

    authors = [
        a.find("atom:name", ATOM_NS).text.strip()
        for a in entry.findall("atom:author", ATOM_NS)
        if a.find("atom:name", ATOM_NS) is not None
    ]

    return {
        "title": _text("atom:title").replace("\n", " ").strip(),
        "authors": "; ".join(authors),
        "summary": _text("atom:summary").replace("\n", " ").strip(),
    }

def collect_papers(target: int = TARGET_PAPERS) -> pd.DataFrame:
    all_papers: list[dict] = []
    seen_titles: set[str] = set()

    start = 0
    while len(all_papers) < target:
        xml_text = fetch_batch(start, BATCH_SIZE)
        if xml_text is None:
            logger.warning("Батч не получен, прерываем сбор.")
            break

        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as e:
            logger.error(f"Ошибка парсинга XML: {e}")
            break

        entries = root.findall("atom:entry", ATOM_NS)
        if not entries:
            logger.info("API вернул пустой батч. Завершаем сбор.")
            break

        new_count = 0
        for entry in entries:
            paper = parse_entry(entry)
            key = paper["title"].lower()
            if key in seen_titles:
                continue
            seen_titles.add(key)
            all_papers.append(paper)
            new_count += 1

        logger.info(f"Батч обработан: +{new_count} новых, всего {len(all_papers)}")
        start += BATCH_SIZE

        if new_count == 0:
            logger.info("Новых статей нет, завершаем сбор.")
            break

        time.sleep(SLEEP_BETWEEN_REQUESTS)

    return pd.DataFrame(all_papers)

def clean_and_validate(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    before = len(df)
    df = df.drop_duplicates(subset="title").reset_index(drop=True)
    logger.info(f"Удаление дубликатов по title: {before} -> {len(df)}")

    df = df[["title", "authors", "summary"]]
    return df

def print_summary(df: pd.DataFrame) -> None:
    if df.empty:
        logger.warning("Датасет пуст.")
        return

    print("\n" + "=" * 60)
    print("СВОДКА ПО ДАТАСЕТУ (astro-ph, май 2026)")
    print("=" * 60)
    print(f"Всего статей:       {len(df)}")
    print(f"Уникальных авторов: {df['authors'].str.split('; ').explode().nunique()}")
    print(f"Средняя длина аннотации: {df['summary'].str.len().mean():.0f} символов")
    print("=" * 60 + "\n")

def main() -> None:
    logger.info("Старт сбора данных с arXiv (astro-ph, май 2026)...")
    df = collect_papers(TARGET_PAPERS)
    df = clean_and_validate(df)
    print_summary(df)

    if not df.empty:
        df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
        logger.info(f"Датасет сохранён: {OUTPUT_CSV} ({len(df)} строк)")
    else:
        logger.error("Датасет пуст, файл не сохранён.")

if __name__ == "__main__":
    main()