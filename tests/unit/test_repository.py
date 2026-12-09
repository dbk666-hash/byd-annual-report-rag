import pytest
from sqlalchemy.exc import IntegrityError


def test_session_lookup_and_listing(repository):
    older = repository.create_chat_session("较早会话")
    newer = repository.create_chat_session("较新会话")
    repository.session.commit()

    details = repository.get_session(older.id)
    assert details["title"] == older.title
    assert details["created_at"] is not None
    assert [chat["id"] for chat in repository.get_all_sessions()] == [newer.id, older.id]
    assert repository.get_session(newer.id + 1) is None


@pytest.mark.parametrize(
    ("order", "expected_content"),
    [("asc", "第三条"), ("desc", "第一条")],
)
def test_message_pages_are_sorted_and_isolated_by_session(repository, order, expected_content):
    chat_id = repository.create_chat_session("当前会话").id
    other_chat_id = repository.create_chat_session("其他会话").id
    for content in ("第一条", "第二条", "第三条"):
        repository.add_message(chat_id, content, "user")
    repository.add_message(other_chat_id, "其他内容", "user")

    page = repository.get_messages(chat_id, order=order, page=2, page_size=2)

    assert (page["session_id"], page["page"], page["page_size"], page["total"]) == (
        chat_id, 2, 2, 3,
    )
    assert [message.content for message in page["messages"]] == [expected_content]
    recent = repository.get_recent_messages(chat_id, limit=2)
    assert [message.content for message in recent] == ["第二条", "第三条"]


def test_message_requires_an_existing_session(repository):
    with pytest.raises(IntegrityError):
        repository.add_message(999, "孤立消息", "user")
