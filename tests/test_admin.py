"""Tests for the admin stats and unknown-message endpoints."""

import pytest

from app import create_app
from chatbot.analytics import ConversationLog


class StubManager:
    """Stand-in for DialogueManager: answers without loading the model."""

    def __init__(self):
        self.next_result = {
            "session_id": "stub-session",
            "reply": "hello",
            "intent": "greeting",
            "confidence": 0.9,
            "slots": {},
            "pending_slot": "",
            "handoff_requested": False,
        }

    def handle(self, session_id, text):
        result = dict(self.next_result)
        result["session_id"] = session_id
        return result

    def reset(self, session_id):
        pass


@pytest.fixture
def log():
    return ConversationLog()


@pytest.fixture
def client(log):
    app = create_app({
        "TESTING": True,
        "DIALOGUE_MANAGER": StubManager(),
        "RATE_LIMIT_PER_MINUTE": 0,
        "ADMIN_TOKEN": "test-admin-token",
        "CONVERSATION_LOG": log,
    })
    return app.test_client()


def _auth(token="test-admin-token"):
    return {"Authorization": f"Bearer {token}"}


def test_stats_requires_token(client):
    assert client.get("/api/admin/stats").status_code == 401
    res = client.get("/api/admin/stats", headers=_auth("wrong-token"))
    assert res.status_code == 401
    assert res.get_json() == {"error": "unauthorized"}


def test_stats_reports_logged_turns(client, log):
    client.post("/api/chat", json={"session_id": "s1", "message": "hello"})
    client.post("/api/chat", json={"session_id": "s1", "message": "hello"})
    res = client.get("/api/admin/stats", headers=_auth())
    assert res.status_code == 200
    body = res.get_json()
    assert body["total_turns"] == 2
    assert body["sessions"] == 1
    assert body["intents"] == {"greeting": 2}
    assert body["fallback_rate"] == 0.0


def test_unknown_lists_fallback_turns(client, log):
    log.record("s1", "what is the bitcoin price", "fallback", 0.2)
    log.record("s2", "what is the bitcoin price", "fallback", 0.15)
    log.record("s1", "hello", "greeting", 0.95)
    res = client.get("/api/admin/unknown", headers=_auth())
    assert res.status_code == 200
    unknown = res.get_json()["unknown_messages"]
    assert len(unknown) == 1
    assert unknown[0]["count"] == 2
    assert "bitcoin" in unknown[0]["message"]


def test_unknown_limit_param(client, log):
    for i in range(3):
        log.record(f"s{i}", f"mystery question {i}", "fallback", 0.1)
    res = client.get("/api/admin/unknown?limit=2", headers=_auth())
    assert len(res.get_json()["unknown_messages"]) == 2
    res = client.get("/api/admin/unknown?limit=abc", headers=_auth())
    assert res.status_code == 200


def test_admin_endpoints_disabled_without_token(log):
    app = create_app({
        "TESTING": True,
        "DIALOGUE_MANAGER": StubManager(),
        "CONVERSATION_LOG": log,
    })
    client = app.test_client()
    res = client.get("/api/admin/stats", headers=_auth())
    assert res.status_code == 503
    assert res.get_json() == {"error": "admin endpoints are disabled"}
    res = client.get("/api/admin/unknown", headers=_auth())
    assert res.status_code == 503


def test_chat_turns_are_logged_with_redaction(client, log):
    client.post("/api/chat", json={
        "session_id": "s1",
        "message": "my name is Ahmed, call 03001234567"})
    assert len(log.turns) == 1
    stored = log.turns[0]
    assert stored["intent"] == "greeting"
    assert "Ahmed" not in stored["message"]
    assert "03001234567" not in stored["message"]
    assert stored["session"] != "s1"
