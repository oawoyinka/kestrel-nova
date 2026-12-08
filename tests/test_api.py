import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["USE_SENTENCE_TRANSFORMERS"] = "false"

from fastapi.testclient import TestClient
from app.main import app

client_context = TestClient(app)
client_context.__enter__()
client = client_context

def test_health_contract():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_answer_has_exact_citation():
    response = client.post("/ask", json={"question": "How much paternity leave do I get?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answered"] is True
    assert body["question"] == "How much paternity leave do I get?"
    assert body["citations"][0]["doc_id"] == "08_parental_leave_policy"
    assert body["citations"][0]["section"] == "2"
    assert body["citations"][0]["quote"] == "Fathers and partners receive 10 working days of paternity leave at full pay."

def test_unknown_topic_is_refused():
    response = client.post("/ask", json={"question": "What is the pension contribution percentage?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answered"] is False
    assert body["citations"] == []

def test_invalid_questions_return_422():
    for payload in ({}, {"question": "   "}, {"question": "x" * 1001}):
        response = client.post("/ask", json=payload)
        assert response.status_code == 422
        assert "error" in response.json()
