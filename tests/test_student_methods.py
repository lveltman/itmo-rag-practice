"""Проверки улучшенных методов без сети: ответы API подменяются."""
import httpx
import pytest

import provider
import rag
import student


@pytest.fixture(autouse=True)
def isolate_api(monkeypatch, tmp_path):
    monkeypatch.setattr(provider, "KEY", "test-token")
    monkeypatch.setattr(provider, "CACHE", tmp_path)
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: pytest.fail("Сеть в тестах запрещена"))


def fake_embeddings(monkeypatch, vector_for):
    seen = []
    def fake(endpoint, **payload):
        assert endpoint == "embeddings"
        seen.extend(payload["input"])
        return {"data": [{"index": i, "embedding": vector_for(t)} for i, t in enumerate(payload["input"])]}
    monkeypatch.setattr(provider, "request", fake)
    return seen


def test_v2_indexes_headers_but_returns_original_chunks(monkeypatch):
    question = "Тест"
    # Близок к вопросу только фрагмент, у которого в шапке раздела указан Standard.
    seen = fake_embeddings(monkeypatch, lambda t: [1, 0] if t == question or "§ 1. Standard" in t else [0, 1])
    docs = [dict(c) for c in rag.CHUNKS]
    hits = student.search_v2(question, 2)
    assert docs == rag.CHUNKS
    assert list(student.context_texts()) == seen[1:]
    assert hits[0]["id"] == "CARD-01:1" and hits[0]["score"] == pytest.approx(1.0)
    original = next(c for c in rag.CHUNKS if c["id"] == "CARD-01:1")
    assert all(hits[0][key] == value for key, value in original.items())
    assert hits[0]["metric"] == "cos" and len(hits) == 2


def test_context_text_keeps_csv_columns_and_document_dates():
    by_id = {c["id"]: t for c, t in zip(rag.CHUNKS, student.context_texts())}
    assert "MCC,описание,базовый кешбэк" in by_id["MCC-09:5"]
    assert "01.09.2026 — 31.12.2026" in by_id["ATM-03:2"]
    assert "tariffs/future/" in by_id["ATM-04:1"]


def test_bm25_prefers_exact_code():
    scores = student.bm25_index().scores("MCC 5814")
    best = max(range(len(scores)), key=scores.__getitem__)
    assert rag.CHUNKS[best]["id"] == "MCC-09:5"


def test_ranks_keep_original_order_on_ties():
    assert student.ranks([0.5, 0.9, 0.5]) == [2, 1, 3]


def test_v4_skips_duplicate_text(monkeypatch):
    # И векторы, и BM25 ставят наверх две копии одного текста: FAQ-07 и MEM-07.
    question = "С картой Standard можно бесплатно снимать до 100 000 рублей в месяц?"
    fake_embeddings(monkeypatch, lambda t: [1, 0] if t == question or "до 100 000 рублей" in t else [0, 1])
    v3 = [h["id"] for h in student.search_v3(question, 2)]
    v4 = student.search_v4(question, 2)
    assert v3 == ["FAQ-07:1", "MEM-07:1"]
    assert [h["id"] for h in v4][0] == "FAQ-07:1" and len(v4) == 2
    assert len({student.same_text(h["text"]) for h in v4}) == 2
    assert all(h["metric"] == "rrf" for h in v4)


def test_methods_registered():
    assert all(callable(fn) for fn in student.METHODS.values()) and len(student.METHODS) == 3
