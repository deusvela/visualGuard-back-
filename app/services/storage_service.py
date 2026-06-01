import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


BASE_DIR = Path(__file__).resolve().parent.parent
STORAGE_DIR = BASE_DIR / "storage"

BASELINES_DIR = STORAGE_DIR / "baselines"
CURRENT_DIR = STORAGE_DIR / "current"
RESULTS_DIR = STORAGE_DIR / "results"
BASELINES_INDEX_PATH = STORAGE_DIR / "baselines_index.json"


def ensure_storage_dirs() -> None:
    # создаём папки для хранения эталонов, текущих снимков и результатов сравнения
    for directory in (BASELINES_DIR, CURRENT_DIR, RESULTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    # создаём json-индекс, если он ещё не был создан
    if not BASELINES_INDEX_PATH.exists():
        BASELINES_INDEX_PATH.write_text("{}", encoding="utf-8")


def get_current_datetime() -> str:
    # возвращаем текущую дату в utc формате для записи времени создания и обновления
    return datetime.now(timezone.utc).isoformat()


def read_baselines_index() -> dict:
    # читаем json-индекс, где хранится связь между адресом страницы и id эталона
    ensure_storage_dirs()

    try:
        return json.loads(BASELINES_INDEX_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def write_baselines_index(index: dict) -> None:
    # сохраняем обновлённый индекс эталонных изображений
    BASELINES_INDEX_PATH.write_text(
        json.dumps(index, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def get_baseline_record_by_page_url(page_url: str | None) -> dict | None:
    # ищем запись об эталоне по адресу страницы
    if not page_url:
        return None

    index = read_baselines_index()

    return index.get(page_url)


def get_baseline_record_by_id(baseline_id: str) -> dict | None:
    # ищем запись об эталоне по его uuid
    index = read_baselines_index()

    for record in index.values():
        if record.get("baselineId") == baseline_id:
            return record

    return None


def create_or_update_baseline_record(page_url: str | None) -> dict:
    # создаём новую запись эталона или обновляем существующую для этой страницы
    if not page_url:
        page_url = "unknown-page"

    index = read_baselines_index()
    existing_record = index.get(page_url)

    now = get_current_datetime()

    if existing_record:
        existing_record["updatedAt"] = now
        index[page_url] = existing_record
        write_baselines_index(index)

        return existing_record

    record = {
        "baselineId": str(uuid4()),
        "pageUrl": page_url,
        "createdAt": now,
        "updatedAt": now,
    }

    index[page_url] = record
    write_baselines_index(index)

    return record


def delete_baseline_record_by_id(baseline_id: str) -> dict | None:
    # удаляем запись эталона из индекса по его uuid
    index = read_baselines_index()

    page_url_to_delete = None
    deleted_record = None

    for page_url, record in index.items():
        if record.get("baselineId") == baseline_id:
            page_url_to_delete = page_url
            deleted_record = record
            break

    if page_url_to_delete:
        del index[page_url_to_delete]
        write_baselines_index(index)

    return deleted_record


def get_baseline_path_by_id(baseline_id: str) -> Path:
    # возвращаем путь к эталонному изображению
    return BASELINES_DIR / f"{baseline_id}.png"


def get_current_path_by_id(baseline_id: str) -> Path:
    # возвращаем путь к текущему изображению, полученному при проверке
    return CURRENT_DIR / f"{baseline_id}.png"


def get_diff_path_by_id(baseline_id: str) -> Path:
    # возвращаем путь к изображению с выделенными отличиями
    return RESULTS_DIR / f"{baseline_id}_diff.png"


def delete_page_files_by_id(baseline_id: str) -> None:
    # удаляем все файлы, связанные с выбранным эталоном
    paths = (
        get_baseline_path_by_id(baseline_id),
        get_current_path_by_id(baseline_id),
        get_diff_path_by_id(baseline_id),
    )

    for path in paths:
        if path.exists():
            path.unlink()