from datetime import datetime
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from rag_project.schemas.chat import ChatRequest
from rag_project.schemas.history import MessagePageResponse, SessionResponse


@pytest.mark.parametrize(
    ("data", "invalid_field"),
    [
        ({"session_id": 0, "question": "你好"}, "session_id"),
        ({"session_id": 1}, "question"),
        ({"session_id": 1, "question": []}, "question"),
    ],
)
def test_chat_request_validates_required_fields(data, invalid_field):
    with pytest.raises(ValidationError) as error:
        ChatRequest.model_validate(data)
    assert error.value.errors()[0]["loc"] == (invalid_field,)


def test_history_schemas_read_object_attributes_and_serialize_timestamps():
    created_at = datetime(2024, 12, 31, 12)
    session = SimpleNamespace(id=1, title="测试会话", created_at=created_at)
    message = SimpleNamespace(
        id=2, session_id=1, role="user", content="你好", created_at=created_at,
    )

    assert SessionResponse.model_validate(session).model_dump(mode="json") == {
        "id": 1, "title": "测试会话", "created_at": "2024-12-31T12:00:00",
    }
    page = MessagePageResponse(
        session_id=1, title="测试会话", page=1, page_size=10, total=1, messages=[message],
    )
    assert page.model_dump(mode="json")["messages"] == [{
        "id": 2, "session_id": 1, "role": "user", "content": "你好",
        "created_at": "2024-12-31T12:00:00",
    }]
