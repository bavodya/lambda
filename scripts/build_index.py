"""Собирает векторную базу ChromaDB из data/knowledge/knowledge.json."""

import hashlib
import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_PATH = ROOT / "data" / "knowledge" / "knowledge.json"
CHROMA_PATH = ROOT / "chroma_db"
COLLECTION_NAME = "knowledge_cards"
MODEL_NAME = "intfloat/multilingual-e5-small"


def read_knowledge():
    """Возвращает карточки и отпечаток данных для проверки индекса."""
    source = KNOWLEDGE_PATH.read_bytes()
    return json.loads(source), hashlib.sha256(source).hexdigest()


def build_index(model=None, *, client=None, knowledge=None) -> int:
    """Пересобирает базу и возвращает число карточек в ней."""
    cards, fingerprint = read_knowledge() if knowledge is None else knowledge

    if model is None:
        model = SentenceTransformer(MODEL_NAME)

    # Модели E5 ждут префикс "passage: " у документов
    texts = [f"passage: {c['topic']}. {c['title']}. {c['text']}" for c in cards]
    embeddings = model.encode(texts, normalize_embeddings=True).tolist() if texts else []

    metadatas = []
    for card in cards:
        # Карточку целиком храним строкой, чтобы потом вернуть без изменений
        meta = {"card": json.dumps(card, ensure_ascii=False)}
        # Флаги вида err_odz=True нужны для фильтра по типу ошибки
        for error_type in card["error_types"]:
            meta[f"err_{error_type}"] = True
        metadatas.append(meta)

    if client is None:
        client = chromadb.PersistentClient(path=str(CHROMA_PATH))

    # Удаляем старую коллекцию, чтобы в ней не остались старые карточки
    try:
        client.delete_collection(COLLECTION_NAME)
    except chromadb.errors.NotFoundError:
        pass
    collection = client.create_collection(
        COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )

    if cards:
        collection.add(
            ids=[c["id"] for c in cards],
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
    collection.modify(metadata={
        "knowledge_sha256": fingerprint,
        "embedding_model": MODEL_NAME,
    })
    return collection.count()


if __name__ == "__main__":
    print("Карточек в базе:", build_index())
