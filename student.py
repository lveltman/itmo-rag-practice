"""Решение команды. Начните с tasks/01-vector.md."""
import rag


def search(question, k=2):
    """Бейзлайн: косинусная близость эмбеддинга вопроса и текстов фрагментов."""
    chunks = rag.CHUNKS
    texts = [chunk["text"] for chunk in chunks]
    query, matrix = rag.vectors(question, texts)
    scores = [rag.cosine(query, vector) for vector in matrix]
    return rag.ranked(chunks, scores, k, metric="cos")


# Новые варианты появятся в меню после перезапуска сервера.
# Пример после написания функции search_v2: METHODS = {"Версия 2": search_v2}
METHODS = {}
