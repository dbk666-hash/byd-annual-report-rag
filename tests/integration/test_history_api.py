def test_create_session(client):
    response = client.post("/api/sessions", params={"title": "pytest测试会话"})

    assert response.status_code == 200
    data = response.json()
    assert data["title"] == "pytest测试会话"
    assert data["session_id"] > 0


def test_get_all_sessions(client):
    first = client.post("/api/sessions", params={"title": "较早会话"}).json()
    second = client.post("/api/sessions", params={"title": "较新会话"}).json()

    response = client.get("/api/sessions")
    assert response.status_code == 200
    assert [chat["id"] for chat in response.json()] == [second["session_id"], first["session_id"]]

    details = client.get(f"/api/sessions/{first['session_id']}")
    assert details.status_code == 200
    assert details.json()["title"] == "较早会话"


def test_unknown_session(client):
    assert client.get("/api/sessions/999").status_code == 404
    assert client.get("/api/sessions/999/messages").status_code == 404


def test_invalid_page(client):
    response = client.get("/api/sessions/1/messages", params={"page": 0, "page_size": 10})

    assert response.status_code == 422
