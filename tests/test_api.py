from fastapi.testclient import TestClient

from forgeai.app.main import app


def test_health_endpoint():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_generate_endpoint():
    client = TestClient(app)
    response = client.post(
        "/generate",
        json={"prompt": "Summarize the company risk", "max_tokens": 32},
    )
    assert response.status_code == 200
    assert "response" in response.json()


def test_structured_generation_endpoint():
    client = TestClient(app)
    response = client.post(
        "/generate/structured",
        json={
            "prompt": "Summarize the company risk",
            "output_schema": {"company": "string", "risk": "string"},
        },
    )
    assert response.status_code == 200
    assert "response" in response.json()


def test_metrics_endpoint():
    client = TestClient(app)
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "requests_total" in response.json()
