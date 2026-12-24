"""Tests for the static clinical console, UI JSON endpoints, and graceful degradation."""

from __future__ import annotations

from fastapi.testclient import TestClient

import server.app as srv
from mediguard.config import TASKS


def test_console_static_assets_served():
    client = TestClient(srv.app)
    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "MediGuard-AI" in r_html.text
    assert "/static/console.css" in r_html.text
    assert "/static/console.js" in r_html.text
    assert r_html.headers.get("cache-control") == "no-store"

    assert client.get("/static/console.css").status_code == 200
    assert client.get("/static/console.js").status_code == 200


def test_ui_api_lifecycle_all_tasks():
    client = TestClient(srv.app)
    for task in TASKS:
        r_rst = client.post(
            "/api/ui/reset",
            json={"task": task, "seed": 30000, "agent_mode": "Rule-Based", "randomize": True},
        )
        assert r_rst.status_code == 200
        d0 = r_rst.json()
        assert d0["task"] == task
        assert d0["step"] == 0
        assert d0["metrics"] is None
        expected_beds = 4 if task == "triage" else 1
        assert len(d0["current"]) == expected_beds
        assert len(d0["series"]) == 1

        r_step = client.post("/api/ui/step", json={"steps": 1})
        assert r_step.status_code == 200
        d1 = r_step.json()
        assert d1["step"] == 1
        assert len(d1["events"]) == 1
        assert len(d1["series"]) == 2
        assert d1["metrics"] is not None

        r_run = client.post("/api/ui/run", json={})
        assert r_run.status_code == 200
        df = r_run.json()
        assert df["done"] is True
        assert df["step"] == 60
        assert 0.0 <= df["metrics"]["score"] <= 1.0
        assert len(df["series"]) == 61
        assert len(df["events"]) == 60

    r_status = client.get("/api/ui/status")
    assert r_status.status_code == 200
    assert r_status.json()["initialized"] is True


def test_ui_missing_groq_key_graceful_notice(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    client = TestClient(srv.app)

    r_rst = client.post(
        "/api/ui/reset",
        json={"task": "suppression", "seed": 30000, "agent_mode": "Groq LLM", "randomize": True},
    )
    assert r_rst.status_code == 200
    data = r_rst.json()
    assert "GROQ_API_KEY" in data["notice"]

    # Stepping falls back cleanly to rule-based without traceback or Groq call.
    r_step = client.post("/api/ui/step", json={"steps": 5})
    assert r_step.status_code == 200
    ds = r_step.json()
    assert ds["step"] == 1  # clamped to 1 for Groq LLM
    assert "GROQ_API_KEY" in ds["notice"]
    assert ds["last_reason"] == "Rule-based fallback"

    # Run Full refuses cleanly for Groq LLM.
    r_run = client.post("/api/ui/run", json={})
    assert r_run.status_code == 200
    assert "disabled" in r_run.json()["notice"].lower()


def test_ui_missing_rl_weights_graceful_notice(monkeypatch, tmp_path):
    monkeypatch.setattr(srv, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(srv, "_rl_cache", {})
    monkeypatch.delenv("MEDIGUARD_HF_MODEL_REPO", raising=False)
    client = TestClient(srv.app)

    r_rst = client.post(
        "/api/ui/reset",
        json={"task": "suppression", "seed": 30000, "agent_mode": "RL Agent (PPO)", "randomize": True},
    )
    assert r_rst.status_code == 200
    assert "RL weights unavailable" in r_rst.json()["notice"]

    r_step = client.post("/api/ui/step", json={"steps": 1})
    assert r_step.status_code == 200
    ds = r_step.json()
    assert ds["step"] == 1
    assert "RL weights unavailable" in ds["notice"]
    assert ds["last_reason"] == "Rule-based fallback"


def test_resolve_checkpoint_prefers_best_seed(monkeypatch, tmp_path):
    from agents.rl_agent import BEST_SEEDS, resolve_checkpoint

    # Local preference: suppression picks seed_2 even when seed_0 exists.
    sup0 = tmp_path / "suppression" / "seed_0" / "best.pt"
    sup2 = tmp_path / "suppression" / "seed_2" / "best.pt"
    sup0.parent.mkdir(parents=True)
    sup2.parent.mkdir(parents=True)
    sup0.write_bytes(b"0")
    sup2.write_bytes(b"2")
    assert resolve_checkpoint("suppression", models_dir=tmp_path) == sup2

    # HF Hub preference: tries exact best seed path per task before fallbacks.
    requested = []

    def _fake_download(repo_id: str, filename: str) -> str:
        requested.append((repo_id, filename))
        return str(tmp_path / filename.replace("/", "_"))

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download)
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    for task, expected_seed in BEST_SEEDS.items():
        requested.clear()
        resolved = resolve_checkpoint(task, models_dir=empty_dir, hf_repo="user/repo")
        assert resolved is not None
        assert requested[0] == ("user/repo", f"{task}/{expected_seed}/best.pt")
