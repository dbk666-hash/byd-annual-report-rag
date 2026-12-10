from unittest.mock import Mock

import pytest
from langchain_core.documents import Document


def test_hybrid_retrieval_merges_vector_and_bm25_without_duplicate_text(rag_pipeline):
    query = "营业收入"
    bm25 = rag_pipeline.bm25_retriever.invoke(query)
    vector = rag_pipeline.vector_retriever.invoke(query)
    fused = rag_pipeline.ensemble_retriever.invoke(query)

    assert "营业收入" in bm25[0].page_content
    assert vector[0].page_content in {doc.page_content for doc in bm25}
    assert fused[0].page_content == vector[0].page_content
    assert set(doc.page_content for doc in fused) == set(
        doc.page_content for doc in bm25 + vector
    )
    assert len(fused) == len({doc.page_content for doc in fused})


def test_reranker_uses_first_twenty_candidates_and_returns_top_n(rag_pipeline, monkeypatch):
    question = "比亚迪财务数据"
    candidates = [Document(page_content=f"证据 {i}") for i in range(25)]
    retriever = Mock()
    retriever.invoke.return_value = candidates
    predict = Mock(return_value=list(range(20)))
    monkeypatch.setattr(rag_pipeline, "ensemble_retriever", retriever)
    monkeypatch.setattr(rag_pipeline.reranker_model, "predict", predict)

    ranked = rag_pipeline.retrieve_ranked_documents(question, top_n=3)

    assert ranked == [(candidates[i], i) for i in (19, 18, 17)]
    retriever.invoke.assert_called_once_with(question)
    predict.assert_called_once_with(
        [(question, doc.page_content) for doc in candidates[:20]], batch_size=4,
    )


def test_empty_retrieval_skips_reranking(rag_pipeline, monkeypatch):
    retriever = Mock()
    retriever.invoke.return_value = []
    predict = Mock()
    monkeypatch.setattr(rag_pipeline, "ensemble_retriever", retriever)
    monkeypatch.setattr(rag_pipeline.reranker_model, "predict", predict)

    assert rag_pipeline.retrieve_ranked_documents("没有证据的问题") == []
    predict.assert_not_called()


@pytest.mark.parametrize("year", [2023, 2024])
def test_single_year_limits_bm25_and_vector_before_reranking(rag_pipeline, year):
    question = f"比亚迪{year}年营业收入是多少？"
    vector, bm25 = rag_pipeline.year_retrievers[year].retrievers

    assert {doc.metadata["year"] for doc in vector.invoke(question)} == {year}
    assert {doc.metadata["year"] for doc in bm25.invoke(question)} == {year}
    ranked = rag_pipeline.retrieve_ranked_documents(question)
    assert {doc.metadata["source"] for doc, _ in ranked} == {f"data/BYD_{year}.pdf"}
    assert {doc.metadata["year"] for doc, _ in ranked} == {year}


def test_comparison_keeps_both_years_when_one_scores_higher(rag_pipeline, monkeypatch):
    def scores(pairs, **_):
        return [float("2024" in text) for _, text in pairs]

    monkeypatch.setattr(rag_pipeline.reranker_model, "predict", scores)
    question = "比亚迪2023年和2024年营业收入分别是多少？"
    hits = rag_pipeline.retrieve_ranked_documents(question, top_n=2)

    assert [doc.metadata["year"] for doc, _ in hits] == [2024, 2023]


def test_missing_report_year_does_not_search_unrelated_years(rag_pipeline, monkeypatch):
    all_years = Mock()
    predict = Mock()
    monkeypatch.setattr(rag_pipeline, "ensemble_retriever", all_years)
    monkeypatch.setattr(rag_pipeline.reranker_model, "predict", predict)

    assert rag_pipeline.retrieve_ranked_documents("比亚迪2026年营业收入是多少？") == []
    all_years.invoke.assert_not_called()
    predict.assert_not_called()
