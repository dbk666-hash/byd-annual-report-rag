from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy.exc import IntegrityError


@pytest.fixture
def history_service(offline_config):
    from rag_project.repositories.chat_repository import ChatRepository
    from rag_project.services.history_service import HistoryService

    repository = Mock(spec=ChatRepository)
    repository.session = Mock()
    return HistoryService(repository)


def test_create_session_normalizes_title_and_commits(history_service):
    repository = history_service.repository
    repository.create_chat_session.return_value = SimpleNamespace(id=7)

    assert history_service.create_session("  测试会话  ") == {"session_id": 7, "title": "测试会话"}
    repository.create_chat_session.assert_called_once_with("测试会话")
    repository.session.commit.assert_called_once_with()


def test_create_session_rejects_blank_title(history_service):
    with pytest.raises(ValueError, match="会话标题不能为空"):
        history_service.create_session("  ")
    history_service.repository.create_chat_session.assert_not_called()


def test_chat_history_converts_database_roles(history_service):
    repository = history_service.repository
    repository.get_session.return_value = {"id": 7}
    repository.get_recent_messages.return_value = [
        SimpleNamespace(role="user", content="营业收入是多少？"),
        SimpleNamespace(role="assistant", content="请见年报。"),
    ]

    assert history_service.get_chat_history(7) == [
        HumanMessage(content="营业收入是多少？"),
        AIMessage(content="请见年报。"),
    ]
    repository.get_recent_messages.assert_called_once_with(7, limit=10)


def test_chat_history_rejects_unknown_session(history_service):
    history_service.repository.get_session.return_value = None

    with pytest.raises(LookupError, match="会话不存在"):
        history_service.get_chat_history(999)
    history_service.repository.get_recent_messages.assert_not_called()


def test_save_round_rolls_back_if_assistant_message_cannot_be_inserted(repository):
    from rag_project.services.history_service import HistoryService

    service = HistoryService(repository)
    session_id = service.create_session("测试回滚")["session_id"]

    # A missing answer violates the assistant row's NOT NULL constraint.
    with pytest.raises(IntegrityError):
        service.save_round(session_id, "用户问题", None)

    assert repository.get_messages(session_id)["total"] == 0
