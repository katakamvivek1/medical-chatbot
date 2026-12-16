"""Basic tests for the Flask app. Run with:  python -m pytest -q"""

import app as app_module
from app import create_app


def client():
    return create_app().test_client()


def fake_get_answer(message, *args, **kwargs):
    return {"answer": f"Fake answer about: {message}", "sources": ["fake.txt"]}


def test_home_page_loads():
    res = client().get("/")
    assert res.status_code == 200
    assert b"Medical Chatbot" in res.data


def test_health():
    res = client().get("/health")
    assert res.get_json() == {"status": "ok"}


def test_chat_known_topic(monkeypatch):
    monkeypatch.setattr(app_module, "get_answer", fake_get_answer)
    res = client().post("/api/chat", json={"message": "What is a fever?"})
    assert res.status_code == 200
    data = res.get_json()
    assert "fever" in data["answer"]
    assert data["sources"] == ["fake.txt"]


def test_chat_empty_message_rejected():
    res = client().post("/api/chat", json={"message": "   "})
    assert res.status_code == 400


def test_chat_too_long_rejected():
    res = client().post("/api/chat", json={"message": "a" * 1001})
    assert res.status_code == 400


def test_chat_headache(monkeypatch):
    monkeypatch.setattr(app_module, "get_answer", fake_get_answer)
    res = client().post("/api/chat", json={"message": "I have a headache"})
    assert res.status_code == 200
    assert "headache" in res.get_json()["answer"]