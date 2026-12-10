from unittest.mock import Mock, call

import pytest
from fastapi.testclient import TestClient
from langchain_core.callbacks import BaseCallbackHandler


class PromptRecorder(BaseCallbackHandler):
    def __init__(self):
        self.calls = []

    def on_chat_model_start(self, serialized, messages, **kwargs):
        self.calls.extend(messages)


def test_two_turns_stream_and_persist_in_order(client, rag_pipeline, monkeypatch):
    first_question = "营业收入是多少？"
    second_question = "同比呢？"
    rewritten = "2024年营业收入同比增幅是多少？"
    recorder = PromptRecorder()
    retriever = Mock(wraps=rag_pipeline.ensemble_retriever)
    annual_retriever = Mock(wraps=rag_pipeline.year_retrievers[2024])
    monkeypatch.setattr(rag_pipeline, "ensemble_retriever", retriever)
    monkeypatch.setitem(rag_pipeline.year_retrievers, 2024, annual_retriever)
    monkeypatch.setattr(rag_pipeline.model, "callbacks", [recorder])
    monkeypatch.setattr(rag_pipeline.model, "responses", ["第一轮回答", rewritten, "第二轮回答"])
    monkeypatch.setattr(rag_pipeline.model, "i", 0)

    created = client.post("/api/sessions", params={"title": "两轮财报问答"})
    assert created.status_code == 200
    session_id = created.json()["session_id"]

    for question, answer in (
        (first_question, "第一轮回答"), (second_question, "第二轮回答"),
    ):
        with client.stream(
            "POST", "/api/chat/stream", json={"session_id": session_id, "question": question},
        ) as response:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/plain")
            assert "".join(response.iter_text()) == answer

    assert retriever.invoke.call_args_list == [call(first_question)]
    assert annual_retriever.invoke.call_args_list == [call(rewritten)]
    first_prompt, rewrite_prompt, final_prompt = recorder.calls
    assert "营业收入和研发投入" in first_prompt[-1].content
    assert rewrite_prompt[-1].content == second_question
    assert [(message.type, message.content) for message in final_prompt[1:-1]] == [
        ("human", first_question), ("ai", "第一轮回答"),
    ]
    assert second_question in final_prompt[-1].content
    assert rewritten not in final_prompt[-1].content
    assert "报告年份：2024" in final_prompt[-1].content
    assert "报告年份：2023" not in final_prompt[-1].content

    history = client.get(
        f"/api/sessions/{session_id}/messages",
        params={"order": "asc", "page_size": 4},
    )
    assert history.status_code == 200
    assert history.json()["total"] == 4
    assert [(msg["role"], msg["content"]) for msg in history.json()["messages"]] == [
        ("user", first_question), ("assistant", "第一轮回答"),
        ("user", second_question), ("assistant", "第二轮回答"),
    ]


@pytest.mark.parametrize(("session_id", "status"), [(0, 422), (999, 404)])
def test_stream_rejects_invalid_or_unknown_sessions(client, session_id, status):
    response = client.post(
        "/api/chat/stream", json={"session_id": session_id, "question": "测试问题"},
    )

    assert response.status_code == status


def test_stream_prompt_contains_both_requested_reports(client, rag_pipeline, monkeypatch):
    recorder = PromptRecorder()
    monkeypatch.setattr(rag_pipeline.model, "callbacks", [recorder])
    created = client.post("/api/sessions", params={"title": "对比两份年报"})
    assert created.status_code == 200

    response = client.post(
        "/api/chat/stream",
        json={
            "session_id": created.json()["session_id"],
            "question": "比亚迪2023年和2024年营业收入分别是多少？",
        },
    )

    assert response.status_code == 200
    context = recorder.calls[0][-1].content
    assert "报告年份：2023\n来源：data/BYD_2023.pdf\n页码：" in context
    assert "报告年份：2024\n来源：data/BYD_2024.pdf\n页码：" in context
    assert "报告年份：2025" not in context


def test_stream_returns_insufficient_evidence_for_unindexed_year(client, rag_pipeline, monkeypatch):
    recorder = PromptRecorder()
    monkeypatch.setattr(rag_pipeline.model, "callbacks", [recorder])
    created = client.post("/api/sessions", params={"title": "未收录年报"})
    assert created.status_code == 200

    response = client.post(
        "/api/chat/stream",
        json={"session_id": created.json()["session_id"], "question": "比亚迪2026年营业收入是多少？"},
    )

    assert response.status_code == 200
    assert response.text == rag_pipeline.NO_REPORT_CONTEXT
    assert recorder.calls == []


def test_stream_failure_does_not_save_partial_round(app, rag_pipeline, monkeypatch):
    recorder = PromptRecorder()
    monkeypatch.setattr(rag_pipeline.model, "callbacks", [recorder])
    monkeypatch.setattr(rag_pipeline.model, "responses", ["未完成的回答"])
    monkeypatch.setattr(rag_pipeline.model, "i", 0)
    monkeypatch.setattr(rag_pipeline.model, "error_on_chunk_number", 1)

    with TestClient(app, raise_server_exceptions=False) as client:
        created = client.post("/api/sessions", params={"title": "生成失败的会话"})
        assert created.status_code == 200
        session_id = created.json()["session_id"]

        client.post("/api/chat/stream", json={"session_id": session_id, "question": "测试问题"})
        history = client.get(f"/api/sessions/{session_id}/messages")

    assert len(recorder.calls) == 1
    assert history.status_code == 200
    assert history.json()["total"] == 0
