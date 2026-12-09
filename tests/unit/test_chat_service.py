import asyncio
from unittest.mock import Mock

from langchain_core.messages import AIMessage, HumanMessage

from rag_project.services.chat_service import ChatService


def test_first_question_skips_rewrite():
    rag = Mock()
    rag.invoke.return_value = "年报回答"
    rewrite = Mock()
    service = ChatService(rag, rewrite)
    question = "2024年营业收入是多少？"

    assert service.ask(question, []) == "年报回答"
    rewrite.invoke.assert_not_called()
    rag.invoke.assert_called_once_with({
        "question": question, "search_question": question, "chat_history": [],
    })


def test_stream_rewrites_search_question_and_preserves_user_question():
    history = [HumanMessage(content="营业收入？"), AIMessage(content="年报里有披露。")]
    rewrite = Mock()
    rewrite.invoke.return_value = "2024年营业收入的同比增幅是多少？"
    question = "同比呢？"

    async def stream_chunks(inputs):
        assert inputs == {
            "question": question,
            "search_question": rewrite.invoke.return_value,
            "chat_history": history,
        }
        yield "同比"
        yield "增幅"

    rag = Mock(astream=Mock(side_effect=stream_chunks))
    service = ChatService(rag, rewrite)

    async def collect():
        return [chunk async for chunk in service.astream(question, history)]

    assert asyncio.run(collect()) == ["同比", "增幅"]
    rewrite.invoke.assert_called_once_with({"question": question, "chat_history": history})
    rag.astream.assert_called_once()
    rag.invoke.assert_not_called()
