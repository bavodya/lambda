"""Агент-методист: ищет карточки знаний векторным поиском в ChromaDB.

Контракт (CONTRACT.md, раздел 5):
    retrieve(state) -> {"retrieved": [...]}
Если векторный поиск недоступен, работает старый поиск по ключевым словам.
"""

import importlib.util
import json
import logging
from pathlib import Path
from threading import Lock

if __package__:  # файл импортирован как часть проекта
    from . import methodist_keyword_fallback as keyword
else:  # файл запущен напрямую
    import methodist_keyword_fallback as keyword

BUILD_INDEX_PATH = Path(__file__).resolve().parents[3] / "scripts" / "build_index.py"
TOP_K = 3

logger = logging.getLogger(__name__)

_search_cache = None  # модель и коллекция загружаются один раз
_vector_failed = False  # после сбоя не пытаемся загрузить всё заново
_search_lock = Lock()


def _load_build_index():
    """Подключает scripts/build_index.py по пути к файлу."""
    spec = importlib.util.spec_from_file_location("build_index", BUILD_INDEX_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _get_search():
    """Загружает модель и открывает актуальный индекс один раз за процесс."""
    global _search_cache
    with _search_lock:
        if _search_cache is not None:
            return _search_cache

        index = _load_build_index()
        model = index.SentenceTransformer(index.MODEL_NAME)
        client = index.chromadb.PersistentClient(path=str(index.CHROMA_PATH))
        cards, fingerprint = index.read_knowledge()
        try:
            collection = client.get_collection(index.COLLECTION_NAME, embedding_function=None)
        except index.chromadb.errors.NotFoundError:
            collection = None

        metadata = (collection.metadata or {}) if collection is not None else {}
        if (
            collection is None
            or metadata.get("knowledge_sha256") != fingerprint
            or metadata.get("embedding_model") != index.MODEL_NAME
            or collection.count() != len(cards)
        ):
            index.build_index(model, client=client, knowledge=(cards, fingerprint))
            collection = client.get_collection(index.COLLECTION_NAME, embedding_function=None)

        _search_cache = (model, collection)
        return _search_cache


def _vector_search(task: str, error_type: str | None) -> list[dict]:
    """Сначала берёт ближайшие карточки с нужным типом ошибки, потом добирает."""
    model, collection = _get_search()

    # Модели E5 ждут префикс "query: " у запроса
    embedding = model.encode([f"query: {task}"], normalize_embeddings=True).tolist()

    found = {}  # id -> карточка; словарь сохраняет порядок и убирает повторы

    # Проход 1: только карточки с этим типом ошибки
    if error_type and error_type != "none":
        result = collection.query(
            query_embeddings=embedding,
            n_results=TOP_K,
            where={f"err_{error_type}": True},
        )
        for card_id, meta in zip(result["ids"][0], result["metadatas"][0]):
            found[card_id] = json.loads(meta["card"])

    # Проход 2: если набралось меньше TOP_K, добираем из всех карточек
    if len(found) < TOP_K:
        result = collection.query(query_embeddings=embedding, n_results=TOP_K)
        for card_id, meta in zip(result["ids"][0], result["metadatas"][0]):
            found.setdefault(card_id, json.loads(meta["card"]))

    return list(found.values())[:TOP_K]


def retrieve(state) -> dict:
    """Находит до TOP_K карточек, лучшие первыми.

    Читает из state: error_type, task.
    Возвращает: {"retrieved": [карточка, ...]}
    """
    global _vector_failed
    error_type = state.get("error_type")
    task = state.get("task") or ""

    # Ошибки нет: карточки не нужны (как в старой версии)
    if error_type == "none":
        return {"retrieved": []}

    if not _vector_failed:
        try:
            return {"retrieved": _vector_search(task, error_type)}
        except Exception as e:  # любой сбой не должен ронять весь граф
            _vector_failed = True
            logger.warning("Векторный поиск недоступен, включён keyword fallback: %r", e)

    return keyword.retrieve(state)


if __name__ == "__main__":
    demo = {
        "task": "Решите уравнение log_2(x - 1) + log_2(x - 3) = 3",
        "error_type": "odz",
    }
    for c in retrieve(demo)["retrieved"]:
        print("-", c["id"], "|", c["title"])
    print("Использован fallback:", _vector_failed)
