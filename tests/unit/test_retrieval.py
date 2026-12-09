from unittest.mock import Mock

from langchain_core.documents import Document


def test_hybrid_retrieval_merges_vector_and_bm25_without_duplicate_text(rag_pipeline):
    query = "营业收入"
    bm25 = rag_pipeline.bm25_retriever.invoke(query)
    vector = rag_pipeline.vector_retriever.invoke(query)
    fused = rag_pipeline.ensemble_retriever.invoke(query)

    assert "营业收入" in bm25[0].page_content
    assert vector[0].page_content == bm25[0].page_content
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
