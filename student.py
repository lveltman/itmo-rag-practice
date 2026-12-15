"""Решение команды. Начните с tasks/01-vector.md."""
import math
import re
from collections import Counter
from functools import lru_cache

import rag


def search(question, k=2):
    """Бейзлайн: косинусная близость эмбеддинга вопроса и текстов фрагментов."""
    chunks = rag.CHUNKS
    texts = [chunk["text"] for chunk in chunks]
    query, matrix = rag.vectors(question, texts)
    scores = [rag.cosine(query, vector) for vector in matrix]
    return rag.ranked(chunks, scores, k, metric="cos")


# --- Улучшения. Бейзлайн выше не меняется, новые версии сравниваются с ним. ---

def context_text(chunk):
    """Текст для индекса: путь, шапка документа и заголовок раздела перед телом.

    Путь хранит папку (archive, future, faq, training) и название с датами действия,
    шапка — статус и сроки редакции, заголовок — пакет карты или столбцы CSV.
    В выдачу по-прежнему уходит исходный chunk["text"].
    """
    name, header, heading = rag.METADATA[chunk["id"]]
    parts = [chunk["path"], header, heading, chunk["text"]]
    return "\n".join(part for part in parts if part)


@lru_cache(maxsize=1)
def context_texts():
    return [context_text(chunk) for chunk in rag.CHUNKS]


def vector_scores(question):
    query, matrix = rag.vectors(question, list(context_texts()))
    return [rag.cosine(query, vector) for vector in matrix]


def search_v2(question, k=2):
    """v2: тот же косинус, но фрагменты индексируются вместе с заголовками."""
    return rag.ranked(rag.CHUNKS, vector_scores(question), k, metric="cos")


def tokens(text):
    """Слова в нижнем регистре, грубая основа — первые 6 букв (падежи русского языка).

    Числа и коды (5814, T8N31) остаются целиком.
    """
    words = re.findall(r"\w+", text.lower().replace("ё", "е"))
    return [w if any(ch.isdigit() for ch in w) else w[:6] for w in words]


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.docs = [Counter(tokens(text)) for text in texts]
        self.lengths = [sum(doc.values()) for doc in self.docs]
        self.avg = sum(self.lengths) / len(self.lengths)
        df = Counter(term for doc in self.docs for term in doc)
        n = len(self.docs)
        self.idf = {term: math.log(1 + (n - f + 0.5) / (f + 0.5)) for term, f in df.items()}
        self.k1, self.b = k1, b

    def scores(self, question):
        terms = set(tokens(question))
        result = []
        for doc, length in zip(self.docs, self.lengths):
            norm = self.k1 * (1 - self.b + self.b * length / self.avg)
            result.append(sum(self.idf[t] * doc[t] * (self.k1 + 1) / (doc[t] + norm)
                              for t in terms if t in doc))
        return result


@lru_cache(maxsize=1)
def bm25_index():
    return BM25(context_texts())


def ranks(scores):
    """Место каждого фрагмента (с 1) при сортировке по убыванию; ничьи — в исходном порядке."""
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    place = [0] * len(scores)
    for r, i in enumerate(order, 1):
        place[i] = r
    return place


def hybrid_scores(question, c=60):
    """Reciprocal Rank Fusion: складываем 1/(c + место) из векторного поиска и BM25.

    Места, а не сами баллы, потому что косинус и BM25 в разных шкалах.
    """
    vec, lex = ranks(vector_scores(question)), ranks(bm25_index().scores(question))
    return [1 / (c + a) + 1 / (c + b) for a, b in zip(vec, lex)]


def search_v3(question, k=2):
    """v3: v2 + поиск по словам BM25 для точных кодов, чисел и терминов."""
    return rag.ranked(rag.CHUNKS, hybrid_scores(question), k, metric="rrf")


def same_text(text):
    return " ".join(text.lower().split())


def search_v4(question, k=2):
    """v4: v3 без повторов — копия уже выбранного текста не занимает место в top-k."""
    hits, seen = [], set()
    for hit in rag.ranked(rag.CHUNKS, hybrid_scores(question), len(rag.CHUNKS), metric="rrf"):
        key = same_text(hit["text"])
        if key not in seen:
            seen.add(key)
            hits.append(hit)
        if len(hits) == k:
            break
    return hits


# Новые варианты появятся в меню после перезапуска сервера.
METHODS = {
    "v2 · векторы + заголовки": search_v2,
    "v3 · гибрид BM25 + векторы": search_v3,
    "v4 · гибрид без дублей": search_v4,
}
